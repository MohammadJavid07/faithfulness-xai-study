
import math
import re
from typing import Callable, Sequence

import numpy as np

from src.utils.text import normalize_word


def _normalize_for_matching(word: str) -> str:
    """Normalize a word for case-insensitive, punctuation-insensitive matching."""
    normalized = normalize_word(str(word))
    if not re.search(r"\w", normalized):
        return ""
    return normalized


def _rank_explanation_words(
    words: list[str],
    word_scores: dict[str, float],
) -> list[str]:
    """
    Rank unique words present in the input by absolute attribution magnitude.

    Original signed attribution values are preserved during aggregation.
    Words with zero or non-finite scores are excluded.
    """
    present_words = {
        _normalize_for_matching(word)
        for word in words
        if _normalize_for_matching(word)
    }

    aggregated_scores: dict[str, float] = {}

    for word, score in word_scores.items():
        normalized = _normalize_for_matching(word)

        if not normalized or normalized not in present_words:
            continue

        value = float(score)
        if not math.isfinite(value):
            continue

        aggregated_scores[normalized] = (
            aggregated_scores.get(normalized, 0.0) + value
        )

    ranked = [
        (word, score)
        for word, score in aggregated_scores.items()
        if score != 0.0
    ]

    ranked.sort(key=lambda item: (-abs(item[1]), item[0]))

    return [word for word, _ in ranked]


def get_aopc_k_values(
    num_words: int,
    max_steps: int = 10,
    length_fraction: float = 0.5,
) -> list[int]:
    """Return valid cumulative perturbation steps."""
    if num_words <= 0 or max_steps <= 0 or length_fraction <= 0:
        return []

    upper = min(
        int(max_steps),
        int(math.floor(float(length_fraction) * num_words)),
    )

    if upper <= 0:
        return []

    return list(range(1, upper + 1))


def apply_word_mask(
    words: list[str],
    target_words: set[str],
    mask_token: str = "[MASK]",
    drop_masked: bool = False,
) -> str:
    """
    Mask or delete all occurrences of selected normalized word types.
    Matching is case-insensitive and ignores surrounding punctuation.
    """
    normalized_targets = {
        _normalize_for_matching(word)
        for word in target_words
    }
    normalized_targets.discard("")

    result = []

    for word in words:
        normalized = _normalize_for_matching(word)

        if normalized in normalized_targets:
            if not drop_masked and mask_token:
                result.append(mask_token)
        else:
            result.append(word)

    return " ".join(result)


def build_comprehensiveness_texts(
    words: list[str],
    word_scores: dict[str, float],
    k_values: Sequence[int],
    mask_token: str = "[MASK]",
    drop_masked: bool = False,
) -> list[str]:
    """Build texts after cumulatively removing the top-k explanation words."""
    ranked_words = _rank_explanation_words(words, word_scores)

    return [
        apply_word_mask(
            words=words,
            target_words=set(ranked_words[:k]),
            mask_token=mask_token,
            drop_masked=drop_masked,
        )
        for k in k_values
    ]


def build_sufficiency_texts(
    words: list[str],
    word_scores: dict[str, float],
    k_values: Sequence[int],
    mask_token: str = "[MASK]",
    drop_masked: bool = False,
) -> list[str]:
    """Build texts retaining only the top-k explanation word types."""
    ranked_words = _rank_explanation_words(words, word_scores)
    all_word_types = {
        _normalize_for_matching(word)
        for word in words
    }
    all_word_types.discard("")

    texts = []

    for k in k_values:
        kept = set(ranked_words[:k])
        to_remove = all_word_types - kept

        texts.append(
            apply_word_mask(
                words=words,
                target_words=to_remove,
                mask_token=mask_token,
                drop_masked=drop_masked,
            )
        )

    return texts


def evaluate_faithfulness_instance(
    words: list[str],
    word_scores: dict[str, float],
    target_class: int,
    predict_proba_fn: Callable[[list[str]], np.ndarray],
    max_steps: int = 10,
    length_fraction: float = 0.5,
    mask_token: str = "[MASK]",
    drop_masked: bool = False,
) -> dict[str, float]:
    """
    Compute comprehensiveness and sufficiency for one example.

    Both metrics use:
    - The same original predicted class.
    - The same ranked explanation words.
    - The same cumulative k values.
    - The same masking/deletion policy.

    predict_proba_fn must return an array of shape (n_texts, n_classes).
    """
    ranked_words = _rank_explanation_words(words, word_scores)

    k_values = get_aopc_k_values(
        num_words=len(words),
        max_steps=max_steps,
        length_fraction=length_fraction,
    )

    # Do not evaluate more words than the explainer actually identified.
    k_values = [
        k for k in k_values
        if k <= len(ranked_words)
    ]

    if not k_values:
        return {
            "aopc_comprehensiveness": float("nan"),
            "aopc_sufficiency": float("nan"),
            "mean_comprehensiveness": float("nan"),
            "mean_sufficiency": float("nan"),
            "matched_word_count": float(len(ranked_words)),
            "evaluated_k_count": 0.0,
        }

    orig_text = " ".join(words)

    comp_texts = build_comprehensiveness_texts(
        words=words,
        word_scores=word_scores,
        k_values=k_values,
        mask_token=mask_token,
        drop_masked=drop_masked,
    )

    suff_texts = build_sufficiency_texts(
        words=words,
        word_scores=word_scores,
        k_values=k_values,
        mask_token=mask_token,
        drop_masked=drop_masked,
    )

    batch = [orig_text] + comp_texts + suff_texts

    probabilities = np.asarray(
        predict_proba_fn(batch),
        dtype=np.float64,
    )

    if probabilities.ndim != 2:
        raise ValueError(
            "predict_proba_fn must return a 2D array."
        )

    if probabilities.shape[0] != len(batch):
        raise ValueError(
            "Prediction count does not match the number of input texts."
        )

    if not 0 <= int(target_class) < probabilities.shape[1]:
        raise ValueError("target_class is outside the probability columns.")

    probs = probabilities[:, int(target_class)]

    if not np.all(np.isfinite(probs)):
        raise ValueError("Predicted probabilities contain non-finite values.")

    p_orig = float(probs[0])
    n_k = len(k_values)

    p_comp = probs[1:1 + n_k]
    p_suff = probs[1 + n_k:1 + 2 * n_k]

    comp_scores = p_orig - p_comp
    suff_scores = p_orig - p_suff

    aopc_comp = float(np.mean(comp_scores))
    aopc_suff = float(np.mean(suff_scores))

    return {
        "aopc_comprehensiveness": aopc_comp,
        "aopc_sufficiency": aopc_suff,
        "mean_comprehensiveness": aopc_comp,
        "mean_sufficiency": aopc_suff,
        "matched_word_count": float(len(ranked_words)),
        "evaluated_k_count": float(n_k),
    }
