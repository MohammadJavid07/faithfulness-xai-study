import re
from typing import Any


def tokenize_words(text: str) -> list[str]:
    """Split text into non-empty whitespace/punctuation-clean word tokens."""
    return [tok for tok in text.strip().split() if tok]


def normalize_word(word: str) -> str:
    """Normalize a word for matching across explainers/vocabularies."""
    cleaned = re.sub(r"^[^\w]+|[^\w]+$", "", word.lower())
    return cleaned if cleaned else word.lower().strip()


def rank_words_by_score(
    word_scores: dict[str, float],
    descending: bool = True,
) -> list[tuple[str, float]]:
    """Return (word, score) pairs sorted by score (ties broken deterministically)."""
    return sorted(
        word_scores.items(),
        key=lambda item: (-item[1] if descending else item[1], item[0]),
    )


def top_k_words(
    word_scores: dict[str, float],
    k: int,
    descending: bool = True,
) -> list[str]:
    """Return the top-k words for a given score dictionary."""
    if k <= 0:
        return []
    ranked = rank_words_by_score(word_scores, descending=descending)
    return [w for w, _ in ranked[:k]]


def aggregate_scores_to_words(
    words: list[str],
    token_items: list[tuple[str, float]],
) -> dict[str, float]:
    """Map subword/token scores onto whitespace words deterministically."""
    scores = {w: 0.0 for w in words}
    if not words or not token_items:
        return scores

    word_idx = 0
    acc_norm = ""
    target_norm = normalize_word(words[0])

    for tok, val in token_items:
        clean_tok = re.sub(r"^[Ġ▁#]+", "", tok).strip().lower()
        tok_norm = normalize_word(clean_tok)
        if not tok_norm:
            continue

        while word_idx < len(words) - 1 and not target_norm:
            word_idx += 1
            target_norm = normalize_word(words[word_idx])

        scores[words[word_idx]] += float(val)
        acc_norm += tok_norm

        if target_norm and (acc_norm == target_norm or acc_norm.startswith(target_norm)):
            if word_idx < len(words) - 1:
                word_idx += 1
                acc_norm = ""
                target_norm = normalize_word(words[word_idx])

    return scores