from typing import Sequence
import numpy as np
from scipy.stats import spearmanr

from src.utils.text import top_k_words


def compute_spearman_alignment(
    explainer_scores: dict[str, float],
    ground_truth_scores: dict[str, float],
) -> float:
    """
    Compute Spearman rank correlation (rho) across shared words in an instance.
    Returns NaN if fewer than 2 words exist or scores are constant.
    """
    words = list(ground_truth_scores.keys())
    if len(words) < 2:
        return float("nan")

    gt_vec = np.array([float(ground_truth_scores.get(w, 0.0)) for w in words], dtype=np.float64)
    exp_vec = np.array([float(explainer_scores.get(w, 0.0)) for w in words], dtype=np.float64)

    if np.std(gt_vec) == 0.0 or np.std(exp_vec) == 0.0:
        return float("nan")

    corr = spearmanr(exp_vec, gt_vec).statistic
    return float(corr) if corr is not None else float("nan")


def compute_topk_overlap(
    explainer_scores: dict[str, float],
    ground_truth_scores: dict[str, float],
    k: int,
    descending: bool = True,
) -> float:
    """
    Compute fraction of top-k ground-truth words recovered in top-k explainer words.
    Returns NaN if k <= 0 or ground_truth_scores is empty.
    """
    if k <= 0 or not ground_truth_scores:
        return float("nan")

    effective_k = min(k, len(ground_truth_scores))
    gt_top = set(top_k_words(ground_truth_scores, k=effective_k, descending=descending))
    exp_top = set(top_k_words(explainer_scores, k=effective_k, descending=descending))

    if not gt_top:
        return float("nan")

    return float(len(gt_top & exp_top) / len(gt_top))


def evaluate_ground_truth_instance(
    explainer_scores: dict[str, float],
    ground_truth_scores: dict[str, float],
    ks: Sequence[int] = (3, 5),
) -> dict[str, float]:
    """Compute Spearman rho and Top-k overlap metrics for a single example."""
    metrics: dict[str, float] = {
        "spearman_rho": compute_spearman_alignment(explainer_scores, ground_truth_scores)
    }
    for k in ks:
        metrics[f"topk_overlap_{k}"] = compute_topk_overlap(
            explainer_scores,
            ground_truth_scores,
            k=int(k),
        )
    return metrics