Faithfulness in Explainable AI (SST-2)

MSc Data Science research repository comparing LIME, SHAP, and LLM self-explanations across five sentiment classifiers on SST-2:

Model A (LinearLogReg): TF-IDF + L2 Logistic Regression (with exact log-odds feature attributions)

Model B (DistilBERT): Fine-tuned DistilBERT (distilbert-base-uncased)

Model C (Qwen2.5-3B): Instruction-tuned 3B LLM (Qwen/Qwen2.5-3B-Instruct, 4-bit NF4)

Model D (Llama-3.2-3B*): Instruction-tuned 3B LLM (unsloth/Llama-3.2-3B-Instruct-bnb-4bit, 4-bit mirror pending official Meta repo access)

Model E (Mistral-7B): Instruction-tuned 7B LLM (Mistral-7B-Instruct, 4-bit NF4)

Author: M Javid Miakhil (Department of Software Engineering, Graduate School of Natural and Applied Sciences, Atatürk University, Erzurum, Türkiye)

Repository: https://github.com/MohammadJavid07/faithfulness-xai-study

Google Drive Outputs: https://drive.google.com/drive/folders/1QSIHeHpe85_I6Mn2BwVadxA-Rn3DphSy?usp=drive_link

Latest Paper Draft: faithfulness_xai_study_paper_tr-v6.docx (single-column A4, includes Equations 1–9, Tables 1–4, Figures 1–2, and full APA references)

Research Questions

RQ1 (Ground-Truth Alignment): Spearman rank correlation ($\rho$) and Top-$k$ ($k \in \{3, 5\}$) overlap against exact log-odds contributions.

RQ2 (ERASER Faithfulness): Length-capped Area Over the Perturbation Curve (AOPC) for Comprehensiveness and Sufficiency, evaluated with 95% bootstrap confidence intervals and Holm–Bonferroni corrected paired Wilcoxon signed-rank tests.

RQ3 (Shortcut Sensitivity): Behavioral reliance ($\Delta\text{Acc}$) and Top-$k$ ($k \in \{1, 3, 5\}$) detection under a planted 'zxq' shortcut (90% positive / 10% negative training injection).

RQ4 (Stability): Kendall's $\tau$ and Top-$5$ Jaccard similarity under meaning-preserving edits (filler insertion filler and punctuation/case normalization punct_norm).

Setup (Windows PowerShell)

cd D:\faithfulness-xai-study
(& d:\faithfulness-xai-study\.venv\Scripts\Activate.ps1)
$env:PYTHONPATH = "."
pip install -r requirements.txt


Generating 5-Model Tables & Figures

All summary tables and Turkish report figures are generated from a single automated script:

python src\build_5model_report_assets.py


This produces:

outputs/tables/rq4_stability_baselines_fallback.csv (legacy $n=10$ fallback rows for missing DistilBERT and Qwen2.5-3B SHAP metrics)

outputs/5model_bench/table_5model_summary.csv and outputs/5model_bench/table_5model_summary.md

outputs/figures/fig1_rq2_comp_tr.png

outputs/figures/fig2_rq4_stab_tr.png

Summary of Latest 5-Model Results

Accuracy ($n = 10$ 4-bit LLM slice): Llama-3.2-3B* (1.000), Qwen2.5-3B (1.000), Mistral-7B (0.900); baselines: DistilBERT (1.000†), LinearLogReg (0.760*).

Comprehensiveness AOPC (RQ2): Llama-3.2-3B* leads across all three explainers (LIME 0.354, SHAP 0.356, LLM_SelfExp 0.267), followed by Qwen2.5-3B (LIME 0.333, SHAP 0.333, LLM_SelfExp 0.122) and Mistral-7B (LIME 0.146, SHAP 0.184, LLM_SelfExp 0.168). On baselines, SHAP outperforms LIME on both LinearLogReg (0.235 vs. 0.015; prior paired Holm $p = 0.0020$) and DistilBERT (0.402 vs. 0.066; prior paired Holm $p = 0.0020$).

Shortcut Detection (RQ3 on LinearLogReg): Accuracy is 0.5000 with zxq and 0.6000 ablated ($\Delta\text{Acc} = -0.1000$). SHAP detects zxq at 0.8000 (Top-1) and 1.0000 (Top-3 and Top-5), whereas LIME scores 0.0000 across all three cutoffs.

Perturbation Stability (RQ4):

Top-5 Jaccard (LLM_SelfExp): Qwen2.5-3B (0.857), Mistral-7B (0.747), Llama-3.2-3B* (0.623).

Kendall's $\tau$: Llama-3.2-3B* (1.000 on both filler and punct_norm), Mistral-7B (0.778 on filler, 1.000 on punct_norm), LinearLogReg SHAP (0.835 / 0.720), DistilBERT SHAP† (0.735 / 0.652), Qwen2.5-3B SHAP† (0.249 / 0.119).

Key Code Fixes & Reproducibility Notes

Added missing Any typing import in src/metrics/shortcut_eval.py.

Fixed self-referential attention_mask assignment in DistilBERTClassifier.predict_proba (src/models/distilbert_clf.py).

Updated HFCausalSentimentLLM.explain_self parsing for Mistral-7B and Llama-3.2-3B* to match {"label": ..., "top_tokens": [...]}.

Verified unit tests with pytest (4 passed).

Sample & quantization note: Causal LLMs were evaluated on $n = 10$ SST-2 validation slices in 4-bit on Colab T4, whereas LinearLogReg summary values come from outputs/tables/multimodel_*. DistilBERT RQ4 metrics and Qwen2.5-3B SHAP Kendall's $\tau$ use outputs/tables/rq4_stability_baselines_fallback.csv, and Llama-3.2-3B* / Mistral-7B Kendall's $\tau$ use outputs/5model_bench/rq4_kendall_Llama-3.2-3B.csv and rq4_kendall_Mistral-7B.csv.