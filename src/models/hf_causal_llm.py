import json
import math
import re
from typing import Dict, List, Tuple
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


MODEL_REGISTRY = {
    "Qwen2.5-3B": "Qwen/Qwen2.5-3B-Instruct",
    "Llama-3.2-3B": "meta-llama/Llama-3.2-3B-Instruct",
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

        bnb_config = None
        torch_dtype = torch.float16
        if load_in_4bit and torch.cuda.is_available():
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, use_fast=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            quantization_config=bnb_config,
            dtype=torch_dtype,
            device_map="auto" if torch.cuda.is_available() else None,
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

            logits = self.model(**enc).logits[:, -1, :]  # [B, V]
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
        prompt = self._format_prompt(
            f"Classify this SST-2 review (0=negative, 1=positive) and return ONLY JSON with "
            f'keys "label" and "top_tokens" (list of {top_k} exact words from the review with signed weights).\n'
            f"Review: {text}"
        )
        enc = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
        if torch.cuda.is_available():
            enc = {k: v.to(self.model.device) for k, v in enc.items()}

        out = self.model.generate(
            **enc,
            max_new_tokens=self.max_new_tokens_exp,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        gen_ids = out[0][enc["input_ids"].shape[1] :]
        raw = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
        return {"label": None, "top_tokens": [], "raw": raw}