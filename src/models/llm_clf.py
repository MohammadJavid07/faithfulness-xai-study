from pathlib import Path
from typing import Any
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


class InstructionLLMClassifier:
    """Instruction-tuned ~3B LLM wrapper for SST-2 sentiment classification and self-rationale generation."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-3B-Instruct",
        max_new_tokens: int = 96,
        load_in_4bit: bool = True,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.max_new_tokens = int(max_new_tokens)
        self.load_in_4bit = bool(load_in_4bit)
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        model_kwargs: dict[str, Any] = {}
        if torch.cuda.is_available():
            if self.load_in_4bit:
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                )
                model_kwargs["device_map"] = "auto"
            else:
                model_kwargs["torch_dtype"] = torch.float16
                model_kwargs["device_map"] = "auto"
        else:
            model_kwargs["torch_dtype"] = torch.float32

        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, **model_kwargs)
        self.model.eval()

        self._pos_token_ids = self._resolve_label_token_ids(["Positive", "positive", "1"])
        self._neg_token_ids = self._resolve_label_token_ids(["Negative", "negative", "0"])

    def _resolve_label_token_ids(self, candidates: list[str]) -> list[int]:
        ids: list[int] = []
        for cand in candidates:
            enc = self.tokenizer.encode(cand, add_special_tokens=False)
            if enc:
                ids.append(int(enc[0]))
        return list(dict.fromkeys(ids))

    def _build_sentiment_prompt(self, text: str) -> str:
        return (
            "Classify the sentiment of the following movie review as Negative or Positive.\n"
            "Reply with only one word: Negative or Positive.\n\n"
            f"Review: {text}\n"
            "Sentiment:"
        )

    @torch.no_grad()
    def predict_proba(self, texts: list[str], batch_size: int = 8) -> np.ndarray:
        """Return normalized binary class probabilities of shape (N, 2) for [negative, positive]."""
        if not texts:
            return np.zeros((0, 2), dtype=np.float64)

        probs_out: list[list[float]] = []
        for start in range(0, len(texts), int(batch_size)):
            chunk = texts[start : start + int(batch_size)]
            prompts = [self._build_sentiment_prompt(t) for t in chunk]
            encoded = self.tokenizer(
                prompts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            target_dev = next(self.model.parameters()).device
            input_ids = encoded["input_ids"].to(target_dev)
            attention_mask = encoded["attention_mask"].to(target_dev)

            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            next_logits = outputs.logits[:, -1, :].float()
            log_probs = torch.log_softmax(next_logits, dim=-1)

            for row_idx in range(log_probs.shape[0]):
                neg_lp = torch.logsumexp(
                    log_probs[row_idx, self._neg_token_ids], dim=0
                ) if self._neg_token_ids else torch.tensor(-10.0)
                pos_lp = torch.logsumexp(
                    log_probs[row_idx, self._pos_token_ids], dim=0
                ) if self._pos_token_ids else torch.tensor(-10.0)

                pair_probs = torch.softmax(torch.stack([neg_lp, pos_lp]), dim=0).cpu().numpy()
                probs_out.append([float(pair_probs[0]), float(pair_probs[1])])

        return np.asarray(probs_out, dtype=np.float64)

    def predict(self, texts: list[str], batch_size: int = 8) -> np.ndarray:
        probs = self.predict_proba(texts, batch_size=batch_size)
        return np.argmax(probs, axis=-1)

    @torch.no_grad()
    def generate_self_explanation(self, text: str, predicted_label: int) -> str:
        """Generate a natural-language rationale citing influential words from `text`."""
        label_str = "Positive" if int(predicted_label) == 1 else "Negative"
        prompt = (
            "You are explaining a sentiment prediction on a movie review.\n"
            f"Review: {text}\n"
            f"Predicted sentiment: {label_str}\n"
            "List up to 5 key words from the review that most strongly support this sentiment, "
            "ordered from most to least important, separated by commas:\n"
            "Key words:"
        )
        encoded = self.tokenizer(prompt, return_tensors="pt")
        target_dev = next(self.model.parameters()).device
        input_ids = encoded["input_ids"].to(target_dev)
        attention_mask = encoded["attention_mask"].to(target_dev)

        gen_ids = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        prompt_len = input_ids.shape[1]
        new_tokens = gen_ids[0, prompt_len:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()