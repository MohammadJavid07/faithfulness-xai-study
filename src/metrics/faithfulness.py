import math
from typing import Callable, Sequence
import numpy as np

from src.utils.text import top_k_words


def get_aopc_k_values(
    num_words: int,
    max_steps: int = 10,
    length_fraction: float = 0.5,
) -> list[int]:
    """
    Compute valid perturbation step counts k in {1, ..., min(max_steps, floor(length_fraction * |x|))}.
    """
    if num_words <= 1:
        return []
    upper = min(int(max_steps), int(math.floor(float(length_fraction) * num_words)))
    return list(range(1, max(1, upper) + 1))


def apply_word_mask(
    words: list[str],
    target_words: set[str],
    mask_token: str = "[MASK]",
    drop_masked: bool = False,
) -> str:
    """
    Mask or drop words whose exact token string is in `target_words`.
    Preserves sentence length by default when `drop_masked=False`.
    """
    result: list[str] = []
    for w in words:
        if w in target_words:
            if not drop_masked and mask_token:
                result.append(mask_token)
        else:
            result.append(w)
    return " ".join(result)


def build_comprehensiveness_texts(
    words: list[str],
    word_scores: dict[str, float],
    k_values: Sequence[int],
    mask_token: str = "[MASK]",
    drop_masked: bool = False,
) -> list[str]:
    """Build x \\ top-k texts for each k."""
    return [
        apply_word_mask(
            words=words,
            target_words=set(top_k_words(word_scores, k=k, descending=True)),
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
    """Build x_{top-k} texts (retaining only top-k words, masking/dropping all others)."""
    all_words = set(words)
    texts: list[str] = []
    for k in k_values:
        kept = set(top_k_words(word_scores, k=k, descending=True))
        to_mask = all_words - kept
        texts.append(
            apply_word_mask(
                words=words,
                target_words=to_mask,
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
    Compute Comprehensiveness, Sufficiency, and AOPC scores for a single instance.
    `predict_proba_fn(texts)` must return an array of shape (len(texts), 2).
    """
    k_values = get_aopc_k_values(
        num_words=len(words),
        max_steps=max_steps,
        length_fraction=length_fraction,
    )
    if not k_values:
        return {
            "aopc_comprehensiveness": float("nan"),
            "aopc_sufficiency": float("nan"),
            "mean_comprehensiveness": float("nan"),
            "mean_sufficiency": float("nan"),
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
    probs = np.asarray(predict_proba_fn(batch), dtype=np.float64)[:, int(target_class)]

    p_orig = float(probs[0])
    n_k = len(k_values)
    p_comp = probs[1 : 1 + n_k]
    p_suff = probs[1 + n_k : 1 + 2 * n_k]

    comp_scores = p_orig - p_comp
    suff_scores = p_orig - p_suff

    return {
        "aopc_comprehensiveness": float(np.mean(comp_scores)),
        "aopc_sufficiency": float(np.mean(suff_scores)),
        "mean_comprehensiveness": float(np.mean(comp_scores)),
        "mean_sufficiency": float(np.mean(suff_scores)),
    }