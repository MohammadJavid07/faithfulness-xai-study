import json
import math
import re
from typing import Dict, List, Tuple
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


MODEL_REGISTRY = {
    "Qwen2.5-3B": "Qwen/Qwen2.5-3B-Instruct",
    "Llama-3.2-3B": "unsloth/Llama-3.2-3B-Instruct-bnb-4bit",
    "Mistral-7B": "mistralai/Mistral-7B-Instruct-v0.3",
}


class HFCausalSentimentLLM:
    """4-bit T4-safe wrapper for instruction LLMs (predict_proba + LLM_SelfExp)."""

    def __init__(
        self,
        model_key_or_id: str,
        load_in_4bit: bool = True,
        max_new_tokens_exp: int = 160,
    ):
        self.model_id = MODEL_REGISTRY.get(model_key_or_id, model_key_or_id)
        self.max_new_tokens_exp = max_new_tokens_exp

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            use_fast=True,
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Detect whether the checkpoint is already quantized.
        is_prequantized = "bnb-4bit" in self.model_id.lower()

        # Configure 4-bit NF4 quantization for non-quantized models.
        model_kwargs = {
            "device_map": "auto" if torch.cuda.is_available() else None,
        }

        if load_in_4bit and torch.cuda.is_available() and not is_prequantized:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            model_kwargs["quantization_config"] = quantization_config
        else:
            model_kwargs["torch_dtype"] = torch.float16

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            **model_kwargs,
        )

        self.model.eval()
        self._pos_ids = self._candidate_token_ids(["1", " positive", "Positive"])
        self._neg_ids = self._candidate_token_ids(["0", " negative", "Negative"])

    def _candidate_token_ids(self, variants: List[str]) -> List[int]:
        ids = []
        for v in variants:
            enc = self.tokenizer.encode(v, add_special_tokens=False)
            if len(enc) == 1 and enc[0] not in ids:
                ids.append(enc[0])
        return ids

    def _format_prompt(self, user_prompt: str) -> str:
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            messages = [{"role": "user", "content": user_prompt}]
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        return user_prompt

    @torch.inference_mode()
    def predict_proba(self, texts: List[str], batch_size: int = 8) -> List[Tuple[float, float]]:
        probs: List[Tuple[float, float]] = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            prompts = [
                self._format_prompt(
                    "Classify sentiment as 0 (negative) or 1 (positive). Reply with one digit only.\n"
                    f"Review: {t}\nLabel:"
                )
                for t in chunk
            ]
            enc = self.tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            )
            if torch.cuda.is_available():
                enc = {k: v.to(self.model.device) for k, v in enc.items()}

            # Select the logits at the final NON-PADDING token for each prompt.
            # This works with either left- or right-padding and avoids using a
            # padding position as the next-token prediction context.
            outputs = self.model(**enc)
            positions = torch.arange(
                enc["attention_mask"].shape[1],
                device=enc["attention_mask"].device,
            ).unsqueeze(0).expand_as(enc["attention_mask"])
            last_token_positions = positions.masked_fill(
                enc["attention_mask"] == 0, -1
            ).max(dim=1).values
            row_indices = torch.arange(outputs.logits.shape[0], device=outputs.logits.device)
            logits = outputs.logits[row_indices, last_token_positions, :]  # [B, V]
            log_probs = torch.log_softmax(logits.float(), dim=-1)

            for row in range(log_probs.size(0)):
                pos_lp = torch.logsumexp(log_probs[row, self._pos_ids], dim=0).item() if self._pos_ids else -10.0
                neg_lp = torch.logsumexp(log_probs[row, self._neg_ids], dim=0).item() if self._neg_ids else -10.0
                m = max(pos_lp, neg_lp)
                p_pos = math.exp(pos_lp - m) / (math.exp(pos_lp - m) + math.exp(neg_lp - m))
                probs.append((1.0 - p_pos, p_pos))
        return probs


    @torch.inference_mode()
    def explain_self(self, text: str, top_k: int = 5) -> Dict:
        """Generate and validate an LLM self-explanation.

        Each accepted token must appear in the input text and have
        a finite numerical signed weight.
        """
        prompt = self._format_prompt(
            f"Classify this SST-2 review (0=negative, 1=positive). "
            f"Return ONLY valid JSON with this exact structure: "
            f'{{"label": 1, "top_tokens": '
            f'[{{"token": "excellent", "weight": 0.85}}]}}. '
            f"The label must be 0 or 1. "
            f"Each token must be an exact word from the review. "
            f"Each weight must be a finite number, not a string. "
            f"Use positive weights for evidence supporting the predicted "
            f"label and negative weights for evidence opposing it. "
            f"Return at most {top_k} tokens.\n"
            f"Review: {text}"
        )

        enc = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=256,
        )

        if torch.cuda.is_available():
            enc = {k: v.to(self.model.device) for k, v in enc.items()}

        out = self.model.generate(
            **enc,
            max_new_tokens=self.max_new_tokens_exp,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
        )

        gen_ids = out[0][enc["input_ids"].shape[1]:]
        raw = self.tokenizer.decode(
            gen_ids,
            skip_special_tokens=True,
        ).strip()

        result = {
            "label": None,
            "top_tokens": [],
            "valid": False,
            "errors": [],
            "raw": raw,
        }

        match = re.search(r"\{.*\}", raw, re.DOTALL)

        if not match:
            result["errors"].append("No JSON object found.")
            return result

        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            result["errors"].append("Invalid JSON.")
            return result

        if not isinstance(parsed, dict):
            result["errors"].append("JSON output must be an object.")
            return result

        # Validate the predicted label.
        label = parsed.get("label")

        if isinstance(label, bool):
            label = None
        elif isinstance(label, str):
            label_lower = label.strip().lower()
            if label_lower == "negative":
                label = 0
            elif label_lower == "positive":
                label = 1
            elif label_lower in ("0", "1"):
                label = int(label_lower)
            else:
                label = None

        if isinstance(label, int) and label in (0, 1):
            result["label"] = int(label)
        else:
            result["errors"].append("Invalid or missing label.")

        # Identify words actually present in the input review.
        input_words = {
            word.lower()
            for word in re.findall(r"\b[\w']+\b", text)
        }

        # Validate explanation tokens and weights.
        raw_tokens = parsed.get("top_tokens")

        if not isinstance(raw_tokens, list):
            result["errors"].append("'top_tokens' must be a list.")
            return result

        accepted = []
        seen = set()

        for item in raw_tokens:
            if not isinstance(item, dict):
                continue

            token = item.get("token")
            weight = item.get("weight")

            if not isinstance(token, str):
                continue

            token = token.strip()
            normalized = token.lower()

            if not normalized or normalized not in input_words:
                continue

            if normalized in seen:
                continue

            if isinstance(weight, bool) or not isinstance(
                weight, (int, float)
            ):
                continue

            weight = float(weight)

            if not math.isfinite(weight):
                continue

            accepted.append({
                "token": token,
                "weight": weight,
            })
            seen.add(normalized)

            if len(accepted) >= max(0, top_k):
                break

        result["top_tokens"] = accepted

        if not accepted:
            result["errors"].append(
                "No valid token-weight explanations were returned."
            )

        result["valid"] = (
            result["label"] is not None
            and len(accepted) > 0
        )

        return result
