import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from src.analysis.stats import bootstrap_ci, paired_wilcoxon_holm
from src.data.load_sst2 import prepare_sst2_splits
from src.data.perturbations import generate_stability_variants
from src.data.shortcut import build_shortcut_eval_splits, build_shortcut_training_set
from src.explainers.lime_exp import WordLimeExplainer
from src.explainers.llm_rationale import LLMSelfExplainer
from src.explainers.shap_exp import WordShapExplainer
from src.metrics.faithfulness import evaluate_faithfulness_instance
from src.metrics.ground_truth import evaluate_ground_truth_instance
from src.metrics.shortcut_eval import compute_shortcut_detection_rates, compute_shortcut_reliance
from src.metrics.stability import evaluate_stability_pair
from src.models.distilbert_clf import DistilBERTClassifier
from src.models.linear_logreg import LinearLogRegClassifier
from src.models.llm_clf import InstructionLLMClassifier
from src.utils.io import ensure_dir, load_yaml
from src.utils.seed import set_global_seed
from src.utils.text import tokenize_words
from src.viz.plots import plot_metric_by_explainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RQ1-RQ4 across multiple models.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["linear", "distilbert", "llm"],
        choices=["linear", "distilbert", "llm"],
    )
    parser.add_argument("--llm-model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--stability-samples", type=int, default=100)
    parser.add_argument("--distilbert-epochs", type=int, default=2)
    parser.add_argument("--lime-samples", type=int, default=250)
    parser.add_argument("--shap-max-evals", type=int, default=140)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    seed = int(cfg["project"]["seed"])
    set_global_seed(seed=seed)

    splits = prepare_sst2_splits(cfg)
    train_df = splits["train_8k"]
    val_df = splits["val_872"]
    eval_df = splits["eval_200"].iloc[: int(args.max_samples)].reset_index(drop=True)
    stab_df = splits["stability_100"].iloc[: int(args.stability_samples)].reset_index(drop=True)

    # Fit Model A once to provide exact ground-truth word attributions for RQ1
    linear_gt = LinearLogRegClassifier(seed=seed).fit(
        train_df["sentence"].tolist(),
        train_df["label"].tolist(),
    )

    eval_texts = eval_df["sentence"].tolist()
    eval_labels = eval_df["label"].to_numpy(dtype=int)

    lime_exp = WordLimeExplainer(num_samples=int(args.lime_samples), seed=seed)
    shap_exp = WordShapExplainer(max_evals=int(args.shap_max_evals), seed=seed)

    eval_cfg = cfg.get("evaluation", {})
    ks = tuple(int(k) for k in eval_cfg.get("top_k_ground_truth", [3, 5]))
    max_steps = int(eval_cfg.get("max_aopc_steps", 10))
    len_frac = float(eval_cfg.get("max_aopc_length_fraction", 0.5))
    n_boot = int(eval_cfg.get("bootstrap_resamples", 1000))
    ci_level = float(eval_cfg.get("confidence_level", 0.95))

    rq12_rows: list[dict[str, object]] = []
    rq3_rows: list[dict[str, object]] = []
    rq4_rows: list[dict[str, object]] = []
    wilcoxon_rows: list[dict[str, object]] = []

    for m_key in args.models:
        if m_key == "linear":
            model_name = "LinearLogReg"
            clf = linear_gt
        elif m_key == "distilbert":
            model_name = "DistilBERT"
            clf = DistilBERTClassifier().fit(
                train_texts=train_df["sentence"].tolist(),
                train_labels=train_df["label"].tolist(),
                val_texts=val_df["sentence"].tolist(),
                val_labels=val_df["label"].tolist(),
                epochs=int(args.distilbert_epochs),
            )
        else:
            model_name = "InstructionLLM"
            clf = InstructionLLMClassifier(model_name=args.llm_model)

        preds = clf.predict(eval_texts)
        acc = float(np.mean(preds == eval_labels))

        explainer_names = ["LIME", "SHAP"] + (["LLM_SelfExp"] if m_key == "llm" else [])
        llm_exp = LLMSelfExplainer(clf) if m_key == "llm" else None

        comp_by_exp: dict[str, list[float]] = {}

        for exp_name in explainer_names:
            rhos: list[float] = []
            ov3: list[float] = []
            ov5: list[float] = []
            comps: list[float] = []
            suffs: list[float] = []

            for text, pred_cls in zip(eval_texts, preds.tolist()):
                words = tokenize_words(text)
                gt_scores = linear_gt.exact_word_contributions(text, target_class=int(pred_cls))

                if exp_name == "LIME":
                    exp_scores = lime_exp.explain_text(
                        text, clf.predict_proba, target_class=int(pred_cls)
                    )
                elif exp_name == "SHAP":
                    exp_scores = shap_exp.explain_text(
                        text, clf.predict_proba, target_class=int(pred_cls)
                    )
                else:
                    exp_scores = llm_exp.explain_text(text, target_class=int(pred_cls))["word_scores"]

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

            comp_by_exp[exp_name] = comps

            for metric_key, vec in [
                ("spearman_rho", rhos),
                ("topk_overlap_3", ov3),
                ("topk_overlap_5", ov5),
                ("aopc_comprehensiveness", comps),
                ("aopc_sufficiency", suffs),
            ]:
                ci = bootstrap_ci(vec, n_resamples=n_boot, confidence_level=ci_level, seed=seed)
                rq12_rows.append(
                    {
                        "model": model_name,
                        "explainer": exp_name,
                        "metric": metric_key,
                        "mean": ci["mean"],
                        "ci_low": ci["ci_low"],
                        "ci_high": ci["ci_high"],
                        "eval_accuracy": acc,
                    }
                )

            # RQ4 stability on clean model
            for var_name in ("filler", "punct_norm"):
                taus: list[float] = []
                jaccards: list[float] = []
                for idx, row in stab_df.iterrows():
                    orig_txt = str(row["sentence"])
                    pert_txt = generate_stability_variants(orig_txt, seed=seed + int(idx))[var_name]
                    pred_c = int(clf.predict([orig_txt])[0])

                    if exp_name == "LIME":
                        s_orig = lime_exp.explain_text(orig_txt, clf.predict_proba, target_class=pred_c)
                        s_pert = lime_exp.explain_text(pert_txt, clf.predict_proba, target_class=pred_c)
                    elif exp_name == "SHAP":
                        s_orig = shap_exp.explain_text(orig_txt, clf.predict_proba, target_class=pred_c)
                        s_pert = shap_exp.explain_text(pert_txt, clf.predict_proba, target_class=pred_c)
                    else:
                        s_orig = llm_exp.explain_text(orig_txt, target_class=pred_c)["word_scores"]
                        s_pert = llm_exp.explain_text(pert_txt, target_class=pred_c)["word_scores"]

                    pair_m = evaluate_stability_pair(s_orig, s_pert, top_k=5)
                    taus.append(pair_m["kendall_tau"])
                    jaccards.append(pair_m["top_5_jaccard"])

                tau_ci = bootstrap_ci(taus, n_resamples=n_boot, confidence_level=ci_level, seed=seed)
                jac_ci = bootstrap_ci(jaccards, n_resamples=n_boot, confidence_level=ci_level, seed=seed)
                rq4_rows.append(
                    {
                        "model": model_name,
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

        # Paired Wilcoxon comparisons across explainers for comprehensiveness
        pairs = [
            (explainer_names[i], explainer_names[j])
            for i in range(len(explainer_names))
            for j in range(i + 1, len(explainer_names))
        ]
        for left_e, right_e in pairs:
            w_res = paired_wilcoxon_holm(
                comp_by_exp[left_e],
                comp_by_exp[right_e],
                n_comparisons=len(pairs),
            )
            wilcoxon_rows.append(
                {
                    "model": model_name,
                    "metric": "aopc_comprehensiveness",
                    "explainer_a": left_e,
                    "explainer_b": right_e,
                    **w_res,
                }
            )

        # RQ3 shortcut evaluation on linear model (or per model as needed)
        if m_key == "linear":
            train_sc = build_shortcut_training_set(
                train_df, token="zxq", pos_rate=0.90, neg_rate=0.10, seed=seed
            )
            sc_splits = build_shortcut_eval_splits(eval_df, token="zxq", seed=seed)
            clf_sc = LinearLogRegClassifier(seed=seed).fit(
                train_sc["sentence"].tolist(),
                train_sc["label"].tolist(),
            )
            p_present = clf_sc.predict(sc_splits["shortcut_present"]["sentence"].tolist())
            p_ablated = clf_sc.predict(sc_splits["shortcut_ablated"]["sentence"].tolist())
            rel = compute_shortcut_reliance(
                p_present == eval_labels, p_ablated == eval_labels, min_acc_drop=0.15
            )
            present_texts = sc_splits["shortcut_present"]["sentence"].tolist()
            for exp_name in ("LIME", "SHAP"):
                exps = [
                    (
                        lime_exp.explain_text(t, clf_sc.predict_proba, target_class=int(c))
                        if exp_name == "LIME"
                        else shap_exp.explain_text(t, clf_sc.predict_proba, target_class=int(c))
                    )
                    for t, c in zip(present_texts, p_present.tolist())
                ]
                det = compute_shortcut_detection_rates(exps, token="zxq", ks=(1, 3, 5))
                rq3_rows.append(
                    {
                        "model": model_name,
                        "explainer": exp_name,
                        **rel,
                        **det,
                    }
                )

    tables_dir = ensure_dir(cfg["outputs"]["tables_dir"])
    figs_dir = ensure_dir(cfg["outputs"]["figures_dir"])

    df_12 = pd.DataFrame(rq12_rows)
    df_3 = pd.DataFrame(rq3_rows)
    df_4 = pd.DataFrame(rq4_rows)
    df_w = pd.DataFrame(wilcoxon_rows)

    df_12.to_csv(Path(tables_dir) / "multimodel_rq1_rq2.csv", index=False)
    df_3.to_csv(Path(tables_dir) / "multimodel_rq3_shortcut.csv", index=False)
    df_4.to_csv(Path(tables_dir) / "multimodel_rq4_stability.csv", index=False)
    df_w.to_csv(Path(tables_dir) / "multimodel_wilcoxon_holm.csv", index=False)

    comp_plot_df = df_12[df_12["metric"] == "aopc_comprehensiveness"]
    if not comp_plot_df.empty:
        plot_metric_by_explainer(
            df=comp_plot_df,
            metric_col="mean",
            y_label="AOPC Comprehensiveness",
            title="RQ2 Comprehensiveness Across Models and Explainers",
            out_path=Path(figs_dir) / "multimodel_rq2_comp.png",
            group_col="explainer",
            hue_col="model",
            ci_low_col="ci_low",
            ci_high_col="ci_high",
        )
    print("Saved multi-model RQ1-RQ4 tables and figure successfully.")


if __name__ == "__main__":
    main()