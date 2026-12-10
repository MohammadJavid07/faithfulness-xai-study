from typing import Sequence
import numpy as np
from scipy.stats import kendalltau

from src.utils.text import normalize_word, top_k_words


def compute_kendall_tau(
    scores_orig: dict[str, float],
    scores_pert: dict[str, float],
) -> float:
    """
    Compute Kendall's tau rank correlation across words present in both
    original and perturbed score dictionaries (matched by normalized word).
    """
    pert_norm_map: dict[str, list[float]] = {}
    for w, val in scores_pert.items():
        nw = normalize_word(w)
        if nw:
            pert_norm_map.setdefault(nw, []).append(float(val))

    orig_norm_map: dict[str, list[float]] = {}
    for w, val in scores_orig.items():
        nw = normalize_word(w)
        if nw:
            orig_norm_map.setdefault(nw, []).append(float(val))

    shared_keys = sorted(set(orig_norm_map.keys()) & set(pert_norm_map.keys()))
    if len(shared_keys) < 2:
        return float("nan")

    vec_a = np.array([float(np.mean(orig_norm_map[k])) for k in shared_keys], dtype=np.float64)
    vec_b = np.array([float(np.mean(pert_norm_map[k])) for k in shared_keys], dtype=np.float64)

    if np.std(vec_a) == 0.0 or np.std(vec_b) == 0.0:
        return float("nan")

    tau = kendalltau(vec_a, vec_b).statistic
    return float(tau) if tau is not None else float("nan")


def compute_topk_jaccard(
    scores_orig: dict[str, float],
    scores_pert: dict[str, float],
    k: int = 5,
    descending: bool = True,
) -> float:
    """
    Compute Top-k Jaccard similarity |A intersection B| / |A union B|
    using normalized word tokens.
    """
    if k <= 0:
        return float("nan")

    set_a = {normalize_word(w) for w in top_k_words(scores_orig, k=k, descending=descending)}
    set_b = {normalize_word(w) for w in top_k_words(scores_pert, k=k, descending=descending)}
    set_a.discard("")
    set_b.discard("")

    union = set_a | set_b
    if not union:
        return float("nan")

    return float(len(set_a & set_b) / len(union))


def evaluate_stability_pair(
    scores_orig: dict[str, float],
    scores_pert: dict[str, float],
    top_k: int = 5,
) -> dict[str, float]:
    """Compute Kendall's tau and Top-k Jaccard similarity for one original/perturbed pair."""
    return {
        "kendall_tau": compute_kendall_tau(scores_orig, scores_pert),
        f"top_{int(top_k)}_jaccard": compute_topk_jaccard(scores_orig, scores_pert, k=int(top_k)),
    }