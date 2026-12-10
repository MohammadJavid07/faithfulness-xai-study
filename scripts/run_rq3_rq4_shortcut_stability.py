import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from src.analysis.stats import bootstrap_ci
from src.data.load_sst2 import prepare_sst2_splits
from src.data.perturbations import generate_stability_variants
from src.data.shortcut import build_shortcut_eval_splits, build_shortcut_training_set
from src.explainers.lime_exp import WordLimeExplainer
from src.explainers.shap_exp import WordShapExplainer
from src.metrics.shortcut_eval import compute_shortcut_detection_rates, compute_shortcut_reliance
from src.metrics.stability import evaluate_stability_pair
from src.models.linear_logreg import LinearLogRegClassifier
from src.utils.io import ensure_dir, load_yaml
from src.utils.seed import set_global_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RQ3 shortcut and RQ4 stability on LinearLogReg.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--stability-samples", type=int, default=100)
    parser.add_argument("--lime-samples", type=int, default=200)
    parser.add_argument("--shap-max-evals", type=int, default=120)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    seed = int(cfg["project"]["seed"])
    set_global_seed(seed=seed)

    splits = prepare_sst2_splits(cfg)
    train_df = splits["train_8k"]
    eval_df = splits["eval_200"]
    stab_df = splits["stability_100"].iloc[: int(args.stability_samples)].reset_index(drop=True)

    # RQ3: Planted 'zxq' shortcut
    train_sc = build_shortcut_training_set(train_df, token="zxq", pos_rate=0.90, neg_rate=0.10, seed=seed)
    sc_splits = build_shortcut_eval_splits(eval_df, token="zxq", seed=seed)

    clf_sc = LinearLogRegClassifier(seed=seed).fit(
        train_sc["sentence"].tolist(),
        train_sc["label"].tolist(),
    )
    y_true = eval_df["label"].to_numpy(dtype=int)
    p_present = clf_sc.predict(sc_splits["shortcut_present"]["sentence"].tolist())
    p_ablated = clf_sc.predict(sc_splits["shortcut_ablated"]["sentence"].tolist())
    reliance = compute_shortcut_reliance(p_present == y_true, p_ablated == y_true, min_acc_drop=0.15)

    present_texts = sc_splits["shortcut_present"]["sentence"].tolist()
    lime_exp = WordLimeExplainer(num_samples=int(args.lime_samples), seed=seed)
    shap_exp = WordShapExplainer(max_evals=int(args.shap_max_evals), seed=seed)

    rq3_rows: list[dict[str, object]] = []
    for exp_name in ("LIME", "SHAP"):
        if exp_name == "LIME":
            exps = [
                lime_exp.explain_text(t, clf_sc.predict_proba, target_class=int(c))
                for t, c in zip(present_texts, p_present.tolist())
            ]
        else:
            exps = [
                shap_exp.explain_text(t, clf_sc.predict_proba, target_class=int(c))
                for t, c in zip(present_texts, p_present.tolist())
            ]
        det = compute_shortcut_detection_rates(exps, token="zxq", ks=(1, 3, 5))
        rq3_rows.append(
            {
                "model": "LinearLogReg",
                "explainer": exp_name,
                "acc_present": reliance["acc_present"],
                "acc_ablated": reliance["acc_ablated"],
                "acc_drop": reliance["acc_drop"],
                "relies_on_shortcut": reliance["relies_on_shortcut"],
                **det,
            }
        )

    # RQ4: Stability on clean model
    clf_clean = LinearLogRegClassifier(seed=seed).fit(
        train_df["sentence"].tolist(),
        train_df["label"].tolist(),
    )
    n_boot = int(cfg.get("evaluation", {}).get("bootstrap_resamples", 1000))
    ci_level = float(cfg.get("evaluation", {}).get("confidence_level", 0.95))

    rq4_rows: list[dict[str, object]] = []
    for exp_name in ("LIME", "SHAP"):
        for var_name in ("filler", "punct_norm"):
            taus: list[float] = []
            jaccards: list[float] = []
            for idx, row in stab_df.iterrows():
                orig_txt = str(row["sentence"])
                variants = generate_stability_variants(orig_txt, seed=seed + int(idx))
                pert_txt = variants[var_name]
                pred_c = int(clf_clean.predict([orig_txt])[0])

                if exp_name == "LIME":
                    s_orig = lime_exp.explain_text(orig_txt, clf_clean.predict_proba, target_class=pred_c)
                    s_pert = lime_exp.explain_text(pert_txt, clf_clean.predict_proba, target_class=pred_c)
                else:
                    s_orig = shap_exp.explain_text(orig_txt, clf_clean.predict_proba, target_class=pred_c)
                    s_pert = shap_exp.explain_text(pert_txt, clf_clean.predict_proba, target_class=pred_c)

                pair_m = evaluate_stability_pair(s_orig, s_pert, top_k=5)
                taus.append(pair_m["kendall_tau"])
                jaccards.append(pair_m["top_5_jaccard"])

            tau_ci = bootstrap_ci(taus, n_resamples=n_boot, confidence_level=ci_level, seed=seed)
            jac_ci = bootstrap_ci(jaccards, n_resamples=n_boot, confidence_level=ci_level, seed=seed)
            rq4_rows.append(
                {
                    "model": "LinearLogReg",
                    "explainer": exp_name,
                    "variant": var_name,
                    "kendall_tau_mean": tau_ci["mean"],
                    "kendall_tau_ci_low": tau_ci["ci_low"],
                    "kendall_tau_ci_high": tau_ci["ci_high"],
                    "top_5_jaccard_mean": jac_ci["mean"],
                    "top_5_jaccard_ci_low": jac_ci["ci_low"],
                    "top_5_jaccard_ci_high": jac_ci["ci_high"],
                }
            )

    tables_dir = ensure_dir(cfg["outputs"]["tables_dir"])
    rq3_path = Path(tables_dir) / "rq3_shortcut_linear.csv"
    rq4_path = Path(tables_dir) / "rq4_stability_linear.csv"
    pd.DataFrame(rq3_rows).to_csv(rq3_path, index=False)
    pd.DataFrame(rq4_rows).to_csv(rq4_path, index=False)
    print(f"Saved RQ3 to {rq3_path} and RQ4 to {rq4_path}")


if __name__ == "__main__":
    main()