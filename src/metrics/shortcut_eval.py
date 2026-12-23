from typing import Any, Optional
from typing import Sequence
import numpy as np

from src.utils.text import normalize_word, top_k_words


def compute_shortcut_reliance(
    present_correct: Sequence[bool] | np.ndarray,
    ablated_correct: Sequence[bool] | np.ndarray,
    min_acc_drop: float = 0.15,
) -> dict[str, Any]:
    """
    Measure accuracy on shortcut-present vs. shortcut-ablated splits and check
    whether accuracy drops by at least `min_acc_drop` (default 0.15 = 15%).
    """

    p_arr = np.asarray(present_correct, dtype=bool)
    a_arr = np.asarray(ablated_correct, dtype=bool)
    if len(p_arr) == 0 or len(p_arr) != len(a_arr):
        raise ValueError("present_correct and ablated_correct must be non-empty and equal length.")

    acc_present = float(np.mean(p_arr))
    acc_ablated = float(np.mean(a_arr))
    acc_drop = float(acc_present - acc_ablated)

    return {
        "acc_present": acc_present,
        "acc_ablated": acc_ablated,
        "acc_drop": acc_drop,
        "relies_on_shortcut": bool(acc_drop >= float(min_acc_drop)),
    }


def compute_shortcut_detection_rates(
    explanations_scores: Sequence[dict[str, float]],
    token: str = "zxq",
    ks: Sequence[int] = (1, 3, 5),
    reliant_mask: Sequence[bool] | None = None,
) -> dict[str, float]:
    """
    Compute Top-k Shortcut Detection Rate: fraction of evaluated (or shortcut-reliant)
    examples where `token` appears in the explainer's top-k ranked words.
    """
    target_norm = normalize_word(token)
    indices = (
        range(len(explanations_scores))
        if reliant_mask is None
        else [i for i, flag in enumerate(reliant_mask) if bool(flag)]
    )
    idx_list = list(indices)
    if not idx_list:
        return {f"shortcut_detection_top_{int(k)}": float("nan") for k in ks}

    rates: dict[str, float] = {}
    for k in ks:
        k_int = int(k)
        hits = 0
        for i in idx_list:
            top_w = top_k_words(explanations_scores[i], k=k_int, descending=True)
            top_norm = {normalize_word(w) for w in top_w}
            if target_norm in top_norm:
                hits += 1
        rates[f"shortcut_detection_top_{k_int}"] = float(hits / len(idx_list))
    return rates