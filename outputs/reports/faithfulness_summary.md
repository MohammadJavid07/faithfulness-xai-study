# Faithfulness in Explainable AI (SST-2) — Experiment Summary

Generated automatically from experiment output tables.

## RQ1 & RQ2 Multi-Model Results

| model | explainer | metric | mean | ci_low | ci_high | eval_accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| LinearLogReg | LIME | spearman_rho | nan | nan | nan | 0.7600 |
| LinearLogReg | LIME | topk_overlap_3 | 0.0950 | 0.0683 | 0.1250 | 0.7600 |
| LinearLogReg | LIME | topk_overlap_5 | 0.2730 | 0.2370 | 0.3110 | 0.7600 |
| LinearLogReg | LIME | aopc_comprehensiveness | 0.0152 | 0.0094 | 0.0215 | 0.7600 |
| LinearLogReg | LIME | aopc_sufficiency | 0.1135 | 0.0920 | 0.1348 | 0.7600 |
| LinearLogReg | SHAP | spearman_rho | 0.7782 | 0.7564 | 0.7974 | 0.7600 |
| LinearLogReg | SHAP | topk_overlap_3 | 0.7117 | 0.6800 | 0.7433 | 0.7600 |
| LinearLogReg | SHAP | topk_overlap_5 | 0.7690 | 0.7430 | 0.7940 | 0.7600 |
| LinearLogReg | SHAP | aopc_comprehensiveness | 0.2351 | 0.2232 | 0.2464 | 0.7600 |
| LinearLogReg | SHAP | aopc_sufficiency | -0.1647 | -0.1782 | -0.1529 | 0.7600 |

## Paired Wilcoxon-Holm Comparisons

| model | metric | explainer_a | explainer_b | statistic | p_value | p_value_holm | n_pairs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LinearLogReg | aopc_comprehensiveness | LIME | SHAP | 1.0000 | 0.0000 | 0.0000 | 200 |

## RQ3 Shortcut Results (zxq)

| model | explainer | acc_present | acc_ablated | acc_drop | relies_on_shortcut | shortcut_detection_top_1 | shortcut_detection_top_3 | shortcut_detection_top_5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LinearLogReg | LIME | 0.5900 | 0.6500 | -0.0600 | False | 0.0000 | 0.0050 | 0.0150 |
| LinearLogReg | SHAP | 0.5900 | 0.6500 | -0.0600 | False | 0.8350 | 0.8400 | 0.8450 |

## RQ4 Stability Results

| model | explainer | variant | kendall_tau_mean | kendall_tau_ci_low | kendall_tau_ci_high | top_5_jaccard_mean | top_5_jaccard_ci_low | top_5_jaccard_ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LinearLogReg | LIME | filler | nan | nan | nan | 0.9647 | 0.9440 | 0.9833 |
| LinearLogReg | LIME | punct_norm | nan | nan | nan | 0.5005 | 0.4748 | 0.5267 |
| LinearLogReg | SHAP | filler | 0.8360 | 0.8083 | 0.8600 | 0.7672 | 0.7245 | 0.8095 |
| LinearLogReg | SHAP | punct_norm | 0.7204 | 0.6649 | 0.7662 | 0.6775 | 0.6383 | 0.7175 |

## Baseline RQ1 & RQ2 Summary (Linear)

| model | explainer | metric | mean | ci_low | ci_high | eval_accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| LinearLogReg | LIME | spearman_rho | nan | nan | nan | 0.7600 |
| LinearLogReg | LIME | topk_overlap_3 | 0.0950 | 0.0683 | 0.1250 | 0.7600 |
| LinearLogReg | LIME | topk_overlap_5 | 0.2730 | 0.2370 | 0.3110 | 0.7600 |
| LinearLogReg | LIME | aopc_comprehensiveness | 0.0152 | 0.0094 | 0.0215 | 0.7600 |
| LinearLogReg | LIME | aopc_sufficiency | 0.1135 | 0.0920 | 0.1348 | 0.7600 |
| LinearLogReg | SHAP | spearman_rho | 0.7993 | 0.7785 | 0.8171 | 0.7600 |
| LinearLogReg | SHAP | topk_overlap_3 | 0.7333 | 0.6983 | 0.7633 | 0.7600 |
| LinearLogReg | SHAP | topk_overlap_5 | 0.7950 | 0.7720 | 0.8190 | 0.7600 |
| LinearLogReg | SHAP | aopc_comprehensiveness | 0.2409 | 0.2286 | 0.2530 | 0.7600 |
| LinearLogReg | SHAP | aopc_sufficiency | -0.1684 | -0.1819 | -0.1562 | 0.7600 |

## Baseline RQ3 Shortcut Summary (Linear)

| model | explainer | acc_present | acc_ablated | acc_drop | relies_on_shortcut | shortcut_detection_top_1 | shortcut_detection_top_3 | shortcut_detection_top_5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LinearLogReg | LIME | 0.5900 | 0.6500 | -0.0600 | False | 0.0000 | 0.0050 | 0.0150 |
| LinearLogReg | SHAP | 0.5900 | 0.6500 | -0.0600 | False | 0.8300 | 0.8400 | 0.8450 |

## Baseline RQ4 Stability Summary (Linear)

| model | explainer | variant | kendall_tau_mean | kendall_tau_ci_low | kendall_tau_ci_high | top_5_jaccard_mean | top_5_jaccard_ci_low | top_5_jaccard_ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LinearLogReg | LIME | filler | nan | nan | nan | 0.9647 | 0.9440 | 0.9833 |
| LinearLogReg | LIME | punct_norm | nan | nan | nan | 0.5005 | 0.4748 | 0.5267 |
| LinearLogReg | SHAP | filler | 0.8154 | 0.7892 | 0.8378 | 0.7674 | 0.7228 | 0.8072 |
| LinearLogReg | SHAP | punct_norm | 0.7095 | 0.6538 | 0.7535 | 0.6644 | 0.6244 | 0.7040 |
