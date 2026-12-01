# Faithfulness Study of LIME, SHAP, and LLM Self-Explanations

MSc Data Science project investigating whether LIME, SHAP, and LLM-generated explanations reflect actual model behavior vs. human plausibility across linear, DistilBERT, and instruction-tuned LLM sentiment classifiers on SST-2.

## Project Structure
- `configs/`: Experiment, model, explainer, and evaluation settings
- `data/`: Split manifests and local dataset storage (raw/processed gitignored)
- `artifacts/`: Checkpoints, cached predictions, and cached explanations (gitignored)
- `outputs/`: Final figures, tables, and reports
- `src/`: Core modular implementation
- `scripts/`: Step-by-step CLI entrypoints
- `notebooks/`: Colab/Kaggle and exploratory notebooks
- `tests/`: Unit tests for core metrics and alignment logic

## Progress Checklist
- [x] Create GitHub repository
- [x] Clone repository locally
- [ ] Add `.gitignore`, `README.md`, and push initial commit
- [ ] Set up Python environment & dependencies
- [ ] Prepare SST-2 splits (`8,000` train, `872` val, `200` stratified eval)
- [ ] Run RQ1: Transparent linear model & ground-truth agreement
- [ ] Run RQ2: Perturbation faithfulness (Comprehensiveness, Sufficiency, AOPC)
- [ ] Run RQ3: Planted-shortcut (`zxq`) stress test
- [ ] Run RQ4: Perturbation stability (Kendall's τ, Top-5 Jaccard)
- [ ] Run statistical analysis (bootstrap CIs, Wilcoxon + Holm-Bonferroni) & plots