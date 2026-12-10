import re
from typing import Any

from src.utils.text import normalize_word, tokenize_words


def parse_rationale_words(rationale_text: str, max_items: int = 5) -> list[str]:
    """Extract up to `max_items` candidate rationale words from LLM output text."""
    if not rationale_text:
        return []

    # Take first non-empty line or comma/newline-separated items
    cleaned = rationale_text.strip().splitlines()[0]
    cleaned = re.sub(r"^(key words|words|rationale|reasons)\s*:\s*", "", cleaned, flags=re.I)
    raw_parts = re.split(r"[,;\n]+", cleaned)

    extracted: list[str] = []
    for part in raw_parts:
        item = re.sub(r"^\s*[-*•\d.)]+\s*", "", part).strip()
        # Keep first word-like token if a phrase was returned
        tokens = re.findall(r"[A-Za-z0-9_']+", item)
        if tokens:
            cand = tokens[0]
            if cand.lower() not in {x.lower() for x in extracted}:
                extracted.append(cand)
        if len(extracted) >= int(max_items):
            break

    return extracted


def rationale_to_word_scores(
    text: str,
    rationale_words: list[str],
) -> dict[str, float]:
    """
    Convert an ordered list of rationale words into `{word: weight}` aligned to `text`,
    where earlier words receive higher importance (`1.0 / (rank + 1)`).
    """
    words = tokenize_words(text)
    scores: dict[str, float] = {w: 0.0 for w in words}
    if not words or not rationale_words:
        return scores

    norm_to_words: dict[str, list[str]] = {}
    for w in words:
        nw = normalize_word(w)
        if nw:
            norm_to_words.setdefault(nw, []).append(w)

    for rank_idx, rw in enumerate(rationale_words):
        nw = normalize_word(rw)
        if not nw:
            continue
        weight = 1.0 / float(rank_idx + 1)
        for matched_w in norm_to_words.get(nw, []):
            scores[matched_w] = max(scores[matched_w], weight)

    return scores


class LLMSelfExplainer:
    """Wrapper turning `InstructionLLMClassifier.generate_self_explanation` into word scores."""

    def __init__(self, llm_classifier: Any, max_items: int = 5) -> None:
        self.llm = llm_classifier
        self.max_items = int(max_items)

    def explain_text(
        self,
        text: str,
        target_class: int | None = None,
    ) -> dict[str, Any]:
        if target_class is None:
            target_class = int(self.llm.predict([text])[0])

        raw_rationale = self.llm.generate_self_explanation(text, predicted_label=int(target_class))
        parsed_words = parse_rationale_words(raw_rationale, max_items=self.max_items)
        word_scores = rationale_to_word_scores(text, parsed_words)
        return {
            "raw_rationale": raw_rationale,
            "parsed_words": parsed_words,
            "word_scores": word_scores,
        }