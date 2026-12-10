import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from src.analysis.stats import bootstrap_ci, paired_wilcoxon_holm
from src.data.load_sst2 import prepare_sst2_splits
from src.explainers.lime_exp import WordLimeExplainer
from src.explainers.shap_exp import WordShapExplainer
from src.metrics.faithfulness import evaluate_faithfulness_instance
from src.metrics.ground_truth import evaluate_ground_truth_instance
from src.models.linear_logreg import LinearLogRegClassifier
from src.utils.io import ensure_dir, load_yaml
from src.utils.seed import set_global_seed
from src.utils.text import tokenize_words
from src.viz.plots import plot_metric_by_explainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Model A baseline, RQ1, and RQ2.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--lime-samples", type=int, default=300)
    parser.add_argument("--shap-max-evals", type=int, default=160)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    seed = int(cfg["project"]["seed"])
    set_global_seed(seed=seed)

    splits = prepare_sst2_splits(cfg)
    train_df = splits["train_8k"]
    eval_df = splits["eval_200"].iloc[: int(args.max_samples)].reset_index(drop=True)

    clf = LinearLogRegClassifier(seed=seed).fit(
        train_df["sentence"].tolist(),
        train_df["label"].tolist(),
    )

    texts = eval_df["sentence"].tolist()
    labels = eval_df["label"].to_numpy(dtype=int)
    preds = clf.predict(texts)
    acc = float(np.mean(preds == labels))

    lime_exp = WordLimeExplainer(num_samples=int(args.lime_samples), seed=seed)
    shap_exp = WordShapExplainer(max_evals=int(args.shap_max_evals), seed=seed)

    eval_cfg = cfg.get("evaluation", {})
    ks = tuple(int(k) for k in eval_cfg.get("top_k_ground_truth", [3, 5]))
    max_steps = int(eval_cfg.get("max_aopc_steps", 10))
    len_frac = float(eval_cfg.get("max_aopc_length_fraction", 0.5))
    n_boot = int(eval_cfg.get("bootstrap_resamples", 1000))
    ci_level = float(eval_cfg.get("confidence_level", 0.95))

    rows: list[dict[str, object]] = []
    for exp_name in ("LIME", "SHAP"):
        rhos: list[float] = []
        ov3: list[float] = []
        ov5: list[float] = []
        comps: list[float] = []
        suffs: list[float] = []

        for text, pred_cls in zip(texts, preds.tolist()):
            words = tokenize_words(text)
            gt_scores = clf.exact_word_contributions(text, target_class=int(pred_cls))
            if exp_name == "LIME":
                exp_scores = lime_exp.explain_text(
                    text,
                    clf.predict_proba,
                    target_class=int(pred_cls),
                )
            else:
                exp_scores = shap_exp.explain_text(
                    text,
                    clf.predict_proba,
                    target_class=int(pred_cls),
                )

            gt_m = evaluate_ground_truth_instance(exp_scores, gt_scores, ks=ks)
            fa_m = evaluate_faithfulness_instance(
                words=words,
                word_scores=exp_scores,
                target_class=int(pred_cls),
                predict_proba_fn=clf.predict_proba,
                max_steps=max_steps,
                length_fraction=len_frac,
                mask_token="",
                drop_masked=True,
            )
            rhos.append(gt_m["spearman_rho"])
            ov3.append(gt_m.get("topk_overlap_3", float("nan")))
            ov5.append(gt_m.get("topk_overlap_5", float("nan")))
            comps.append(fa_m["aopc_comprehensiveness"])
            suffs.append(fa_m["aopc_sufficiency"])

        for metric_key, vec in [
            ("spearman_rho", rhos),
            ("topk_overlap_3", ov3),
            ("topk_overlap_5", ov5),
            ("aopc_comprehensiveness", comps),
            ("aopc_sufficiency", suffs),
        ]:
            ci = bootstrap_ci(vec, n_resamples=n_boot, confidence_level=ci_level, seed=seed)
            rows.append(
                {
                    "model": "LinearLogReg",
                    "explainer": exp_name,
                    "metric": metric_key,
                    "mean": ci["mean"],
                    "ci_low": ci["ci_low"],
                    "ci_high": ci["ci_high"],
                    "eval_accuracy": acc,
                }
            )

    tables_dir = ensure_dir(cfg["outputs"]["tables_dir"])
    figs_dir = ensure_dir(cfg["outputs"]["figures_dir"])
    summary_df = pd.DataFrame(rows)
    summary_path = Path(tables_dir) / "rq1_rq2_linear_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    comp_df = summary_df[summary_df["metric"] == "aopc_comprehensiveness"]
    plot_metric_by_explainer(
        df=comp_df,
        metric_col="mean",
        y_label="AOPC Comprehensiveness",
        title="RQ2 Comprehensiveness (LinearLogReg)",
        out_path=Path(figs_dir) / "rq2_comp_linear.png",
        group_col="explainer",
        hue_col=None,
    )
    print(f"Saved summary to {summary_path} (eval_200 acc={acc:.4f})")


if __name__ == "__main__":
    main()