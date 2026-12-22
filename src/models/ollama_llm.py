import json
import re
from typing import Dict, List, Tuple
from openai import OpenAI


class OllamaSentimentLLM:
    def __init__(self, model_name: str, base_url: str = "http://localhost:11434/v1"):
        self.model_name = model_name
        self.client = OpenAI(base_url=base_url, api_key="ollama")

    def predict_proba(self, texts: List[str]) -> List[Tuple[float, float]]:
        out = []
        for t in texts:
            resp = self.client.chat.completions.create(
                model=self.model_name,
                temperature=0.0,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            'Return ONLY JSON: {"prob_positive": float_0_to_1}.\n'
                            f"Review: {t}"
                        ),
                    }
                ],
            )
            raw = resp.choices[0].message.content or ""
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            p_pos = 0.5
            if m:
                try:
                    p_pos = max(0.0, min(1.0, float(json.loads(m.group(0)).get("prob_positive", 0.5))))
                except Exception:
                    pass
            out.append((1.0 - p_pos, p_pos))
        return out

    def explain_self(self, text: str, top_k: int = 5) -> Dict:
        resp = self.client.chat.completions.create(
            model=self.model_name,
            temperature=0.0,
            messages=[
                {
                    "role": "user",
                    "content": (
                        f'Return ONLY JSON: {{"label": 0_or_1, "top_tokens": [{{"token": "w", "score": 0.1}}]}} '
                        f"with up to {top_k} words from: {text}"
                    ),
                }
            ],
        )
        raw = resp.choices[0].message.content or ""
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
        return {"label": None, "top_tokens": [], "raw": raw}