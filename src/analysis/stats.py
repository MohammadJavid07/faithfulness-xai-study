from typing import Sequence
import numpy as np
from scipy.stats import wilcoxon


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    n_resamples: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Compute mean and percentile bootstrap confidence interval over valid finite values."""
    arr = np.asarray(values, dtype=np.float64)
    valid = arr[np.isfinite(arr)]
    if len(valid) == 0:
        return {
            "mean": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "n_valid": 0,
        }

    rng = np.random.default_rng(seed)
    n = len(valid)
    boot_means = np.empty(int(n_resamples), dtype=np.float64)
    for i in range(int(n_resamples)):
        sample = valid[rng.integers(0, n, size=n)]
        boot_means[i] = float(np.mean(sample))

    alpha = 1.0 - float(confidence_level)
    ci_low, ci_high = np.percentile(boot_means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {
        "mean": float(np.mean(valid)),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "n_valid": int(n),
    }


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down adjustment to a sequence of p-values."""
    p_arr = np.asarray(p_values, dtype=np.float64)
    m = len(p_arr)
    if m == 0:
        return []

    order = np.argsort(p_arr)
    adjusted = np.empty(m, dtype=np.float64)
    running_max = 0.0

    for rank_idx, orig_idx in enumerate(order):
        scale = m - rank_idx
        val = float(p_arr[orig_idx]) * scale
        running_max = max(running_max, min(1.0, val))
        adjusted[orig_idx] = running_max

    return [float(x) for x in adjusted]


def paired_wilcoxon_holm(
    scores_a: Sequence[float] | np.ndarray,
    scores_b: Sequence[float] | np.ndarray,
    n_comparisons: int | None = None,
) -> dict[str, float]:
    """
    Run two-sided paired Wilcoxon signed-rank test on aligned finite score pairs
    and return raw p-value plus Holm-adjusted p-value.
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    a_valid = a[mask]
    b_valid = b[mask]

    if len(a_valid) < 2 or np.allclose(a_valid, b_valid):
        return {
            "statistic": float("nan"),
            "p_value": 1.0,
            "p_value_holm": 1.0,
            "n_pairs": int(len(a_valid)),
        }

    res = wilcoxon(a_valid, b_valid, zero_method="wilcox", alternative="two-sided")
    raw_p = float(res.pvalue)
    scale = int(n_comparisons) if n_comparisons is not None and n_comparisons > 0 else 1
    holm_p = min(1.0, raw_p * scale)

    return {
        "statistic": float(res.statistic),
        "p_value": raw_p,
        "p_value_holm": float(holm_p),
        "n_pairs": int(len(a_valid)),
    }