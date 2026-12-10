import numpy as np
import pandas as pd

from src.analysis.stats import bootstrap_ci, holm_bonferroni_adjust
from src.data.perturbations import generate_stability_variants
from src.data.shortcut import (
    build_shortcut_eval_splits,
    build_shortcut_training_set,
    remove_shortcut_token,
)
from src.metrics.faithfulness import evaluate_faithfulness_instance, get_aopc_k_values
from src.metrics.ground_truth import evaluate_ground_truth_instance
from src.metrics.shortcut_eval import compute_shortcut_detection_rates, compute_shortcut_reliance
from src.metrics.stability import evaluate_stability_pair


def test_ground_truth_alignment_perfect_and_partial() -> None:
    scores = {"great": 0.9, "film": 0.2, "boring": -0.7, "plot": 0.1, "ending": -0.3}
    res = evaluate_ground_truth_instance(scores, scores, ks=(3, 5))
    assert np.isclose(res["spearman_rho"], 1.0)
    assert res["topk_overlap_3"] == 1.0
    assert res["topk_overlap_5"] == 1.0


def test_aopc_length_cap_and_faithfulness() -> None:
    assert get_aopc_k_values(6, max_steps=10, length_fraction=0.5) == [1, 2, 3]
    assert get_aopc_k_values(30, max_steps=10, length_fraction=0.5) == list(range(1, 11))

    words = ["this", "movie", "is", "truly", "wonderful", "and", "funny", "today"]
    word_scores = {w: 0.0 for w in words}
    word_scores["wonderful"] = 1.0
    word_scores["funny"] = 0.8

    def dummy_predict_proba(texts: list[str]) -> np.ndarray:
        out = []
        for t in texts:
            toks = set(t.split())
            pos_prob = 0.90
            if "wonderful" not in toks:
                pos_prob -= 0.35
            if "funny" not in toks:
                pos_prob -= 0.20
            pos_prob = max(0.01, min(0.99, pos_prob))
            out.append([1.0 - pos_prob, pos_prob])
        return np.asarray(out, dtype=np.float64)

    faith = evaluate_faithfulness_instance(
        words=words,
        word_scores=word_scores,
        target_class=1,
        predict_proba_fn=dummy_predict_proba,
        max_steps=10,
        length_fraction=0.5,
        mask_token="",
        drop_masked=True,
    )
    assert faith["aopc_comprehensiveness"] > 0.0


def test_shortcut_injection_removal_and_detection() -> None:
    df = pd.DataFrame(
        {
            "idx": [0, 1, 2, 3],
            "sentence": ["good movie", "great film", "bad movie", "terrible film"],
            "label": [1, 1, 0, 0],
        }
    )
    train_sc = build_shortcut_training_set(df, token="zxq", pos_rate=1.0, neg_rate=0.0, seed=42)
    assert train_sc.loc[0, "has_shortcut"] and "zxq" in train_sc.loc[0, "sentence"].split()
    assert not train_sc.loc[2, "has_shortcut"] and "zxq" not in train_sc.loc[2, "sentence"].split()

    splits = build_shortcut_eval_splits(df, token="zxq", seed=42)
    assert all("zxq" in s.split() for s in splits["shortcut_present"]["sentence"])
    assert all("zxq" not in s.split() for s in splits["shortcut_ablated"]["sentence"])
    assert remove_shortcut_token("a zxq b") == "a b"

    rel = compute_shortcut_reliance([True, True, True, True], [True, False, True, True], min_acc_drop=0.15)
    assert rel["relies_on_shortcut"] is True

    det = compute_shortcut_detection_rates(
        [{"zxq": 0.9, "good": 0.2}, {"great": 0.8, "zxq": 0.7}],
        token="zxq",
        ks=(1, 3, 5),
    )
    assert det["shortcut_detection_top_1"] == 0.5
    assert det["shortcut_detection_top_3"] == 1.0


def test_stability_and_stats_helpers() -> None:
    orig = "A Really Good Movie."
    variants = generate_stability_variants(orig, seed=42)
    assert "filler" in variants and "punct_norm" in variants

    s1 = {"good": 0.8, "movie": 0.3, "plot": 0.1}
    s2 = {"good": 0.7, "movie": 0.4, "plot": 0.05}
    stab = evaluate_stability_pair(s1, s2, top_k=5)
    assert stab["kendall_tau"] > 0.5
    assert stab["top_5_jaccard"] == 1.0

    ci = bootstrap_ci([0.1, 0.2, 0.3, 0.4], n_resamples=200, seed=42)
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]
    adj = holm_bonferroni_adjust([0.01, 0.04, 0.2])
    assert adj[0] <= adj[1] <= adj[2]