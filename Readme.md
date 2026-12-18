# Faithfulness in Explainable AI (SST-2)

MSc Data Science research repository comparing **LIME**, **SHAP**, and **LLM self-explanations** across three sentiment classifiers on **SST-2**:
- **Model A:** TF-IDF + L2 Logistic Regression (with exact log-odds feature attributions)
- **Model B:** Fine-tuned DistilBERT (`distilbert-base-uncased`)
- **Model C:** Instruction-tuned ~3B LLM (`Qwen/Qwen2.5-3B-Instruct` or similar)

## Research Questions
- **RQ1 (Ground-Truth Alignment):** Spearman rank correlation ($\rho$) and Top-$k$ ($k \in \{3, 5\}$) overlap against exact log-odds contributions.
- **RQ2 (ERASER Faithfulness):** Length-capped Area Over the Perturbation Curve (**AOPC**) for Comprehensiveness and Sufficiency.
- **RQ3 (Shortcut Sensitivity):** Behavioral reliance and Top-$k$ ($k \in \{1, 3, 5\}$) detection under a planted `'zxq'` shortcut (`90%` positive / `10%` negative training injection).
- **RQ4 (Stability):** Kendall's $\tau$ and Top-$5$ Jaccard similarity under meaning-preserving edits (filler insertion and punctuation/case normalization).

## Setup (Windows PowerShell)
```powershell
cd D:\faithfulness-xai-study
(& d:\faithfulness-xai-study\.venv\Scripts\Activate.ps1)
$env:PYTHONPATH = "."
pip install -r requirements.txt