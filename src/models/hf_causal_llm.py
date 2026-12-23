import json
import math
import re
from typing import Dict, List, Tuple

import torch
import transformers.tokenization_utils as tokenization_utils
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

# Compatibility alias for Transformers 5.x.
if not hasattr(tokenization_utils, "PreTrainedTokenizerBase"):
    tokenization_utils.PreTrainedTokenizerBase = PreTrainedTokenizerBase

from lmformatenforcer import JsonSchemaParser
from lmformatenforcer.integrations.transformers import (
    build_transformers_prefix_allowed_tokens_fn,
)

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)


MODEL_REGISTRY = {
    "Qwen2.5-3B": "Qwen/Qwen2.5-3B-Instruct",
    "Llama-3.2-3B": "unsloth/Llama-3.2-3B-Instruct-bnb-4bit",
    "Mistral-7B": "mistralai/Mistral-7B-Instruct-v0.3",
}


class HFCausalSentimentLLM:
    """4-bit T4-safe wrapper for instruction LLMs."""

    def __init__(
        self,
        model_key_or_id: str,
        load_in_4bit: bool = True,
        max_new_tokens_exp: int = 256,
    ):
        self.model_id = MODEL_REGISTRY.get(
            model_key_or_id,
            model_key_or_id,
        )
        self.max_new_tokens_exp = max_new_tokens_exp

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            use_fast=True,
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        is_prequantized = "bnb-4bit" in self.model_id.lower()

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

        self._pos_ids = self._candidate_token_ids(
            ["1", " positive", "Positive"]
        )
        self._neg_ids = self._candidate_token_ids(
            ["0", " negative", "Negative"]
        )

    def _candidate_token_ids(self, variants: List[str]) -> List[int]:
        ids = []

        for variant in variants:
            enc = self.tokenizer.encode(
                variant,
                add_special_tokens=False,
            )

            if len(enc) == 1 and enc[0] not in ids:
                ids.append(enc[0])

        return ids

    def _format_prompt(self, user_prompt: str) -> str:
        if (
            hasattr(self.tokenizer, "apply_chat_template")
            and self.tokenizer.chat_template
        ):
            messages = [
                {"role": "user", "content": user_prompt}
            ]

            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        return user_prompt

    @torch.inference_mode()
    def predict_proba(
        self,
        texts: List[str],
        batch_size: int = 8,
    ) -> List[Tuple[float, float]]:

        probs: List[Tuple[float, float]] = []

        for i in range(0, len(texts), batch_size):
            chunk = texts[i:i + batch_size]

            prompts = [
                self._format_prompt(
                    "Classify sentiment as 0 (negative) or 1 (positive). "
                    "Reply with one digit only.\n"
                    f"Review: {text}\nLabel:"
                )
                for text in chunk
            ]

            enc = self.tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            )

            if torch.cuda.is_available():
                enc = {
                    key: value.to(self.model.device)
                    for key, value in enc.items()
                }

            outputs = self.model(**enc)

            positions = torch.arange(
                enc["attention_mask"].shape[1],
                device=enc["attention_mask"].device,
            ).unsqueeze(0).expand_as(enc["attention_mask"])

            last_token_positions = positions.masked_fill(
                enc["attention_mask"] == 0,
                -1,
            ).max(dim=1).values

            row_indices = torch.arange(
                outputs.logits.shape[0],
                device=outputs.logits.device,
            )

            logits = outputs.logits[
                row_indices,
                last_token_positions,
                :,
            ]

            log_probs = torch.log_softmax(
                logits.float(),
                dim=-1,
            )

            for row in range(log_probs.size(0)):
                pos_lp = (
                    torch.logsumexp(
                        log_probs[row, self._pos_ids],
                        dim=0,
                    ).item()
                    if self._pos_ids
                    else -10.0
                )

                neg_lp = (
                    torch.logsumexp(
                        log_probs[row, self._neg_ids],
                        dim=0,
                    ).item()
                    if self._neg_ids
                    else -10.0
                )

                m = max(pos_lp, neg_lp)

                p_pos = (
                    math.exp(pos_lp - m)
                    / (
                        math.exp(pos_lp - m)
                        + math.exp(neg_lp - m)
                    )
                )

                probs.append((1.0 - p_pos, p_pos))

        return probs

    @torch.inference_mode()
    def explain_self(
        self,
        text: str,
        top_k: int = 5,
    ) -> Dict:
        """Generate and validate a JSON-constrained self-explanation."""

        top_k = max(0, int(top_k))

        result = {
            "label": None,
            "top_tokens": [],
            "valid": False,
            "errors": [],
            "raw": "",
        }

        if top_k == 0:
            result["errors"].append("top_k must be greater than zero.")
            return result

        prompt = self._format_prompt(
            f"Classify this SST-2 review (0=negative, 1=positive). "
            f"Return ONLY valid JSON with this structure: "
            f'{{"label": 1, "top_tokens": '
            f'[{{"token": "excellent", "weight": 0.85}}]}}. '
            f"The label must be 0 or 1. "
            f"Each token must be an exact word from the review. "
            f"Each weight must be a finite number, not a string. "
            f"Use positive weights for evidence supporting the predicted "
            f"label and negative weights for evidence opposing it. "
            f"Return at most {top_k} unique tokens.\n"
            f"Review: {text}"
        )

        enc = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=256,
        )

        if torch.cuda.is_available():
            enc = {
                key: value.to(self.model.device)
                for key, value in enc.items()
            }

        schema = {
            "type": "object",
            "properties": {
                "label": {
                    "type": "integer",
                    "enum": [0, 1],
                },
                "top_tokens": {
                    "type": "array",
                    "maxItems": top_k,
                    "items": {
                        "type": "object",
                        "properties": {
                            "token": {"type": "string"},
                            "weight": {"type": "number"},
                        },
                        "required": ["token", "weight"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["label", "top_tokens"],
            "additionalProperties": False,
        }

        try:
            parser = JsonSchemaParser(schema)

            prefix_allowed_tokens_fn = (
                build_transformers_prefix_allowed_tokens_fn(
                    self.tokenizer,
                    parser,
                )
            )

            out = self.model.generate(
                **enc,
                max_new_tokens=self.max_new_tokens_exp,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                prefix_allowed_tokens_fn=prefix_allowed_tokens_fn,
                return_dict_in_generate=True,
            )

            prompt_length = enc["input_ids"].shape[1]

            gen_ids = out.sequences[0][prompt_length:]

            raw = self.tokenizer.decode(
                gen_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            ).strip()

            result["raw"] = raw

            parsed = json.loads(raw)

        except json.JSONDecodeError:
            result["errors"].append(
                "Invalid JSON returned by constrained generation."
            )
            return result

        except Exception as exc:
            result["errors"].append(
                f"Constrained generation failed: "
                f"{type(exc).__name__}: {exc}"
            )
            return result

        if not isinstance(parsed, dict):
            result["errors"].append(
                "JSON output must be an object."
            )
            return result

        label = parsed.get("label")

        if (
            isinstance(label, int)
            and not isinstance(label, bool)
            and label in (0, 1)
        ):
            result["label"] = label
        else:
            result["errors"].append("Invalid or missing label.")

        input_words = {
            word.lower()
            for word in re.findall(r"\b[\w']+\b", text)
        }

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

            if len(accepted) >= top_k:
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
