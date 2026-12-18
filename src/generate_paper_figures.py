from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = REPO_ROOT / "outputs" / "tables"
FIGURES_DIR = REPO_ROOT / "outputs" / "figures"


def plot_rq2_comprehensiveness(csv_path: Path, out_path: Path) -> Path:
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing CSV: {csv_path}")

    df = pd.read_csv(csv_path)
    for col in ("model", "explainer", "metric"):
        df[col] = df[col].astype(str).str.strip()

    sub = df[df["metric"] == "aopc_comprehensiveness"].copy()
    if sub.empty:
        raise ValueError(
            f"No 'aopc_comprehensiveness' rows in {csv_path}. "
            f"Found metrics: {df['metric'].unique().tolist()}"
        )

    models = ["LinearLogReg", "DistilBERT", "InstructionLLM"]
    explainers = ["LIME", "SHAP", "LLM_SelfExp"]
    offsets = {"LIME": -0.25, "SHAP": 0.0, "LLM_SelfExp": 0.25}

    pivot_m = sub.pivot(index="model", columns="explainer", values="mean").reindex(
        index=models, columns=explainers
    )
    pivot_lo = sub.pivot(index="model", columns="explainer", values="ci_low").reindex(
        index=models, columns=explainers
    )
    pivot_hi = sub.pivot(index="model", columns="explainer", values="ci_high").reindex(
        index=models, columns=explainers
    )

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    x = np.arange(len(models))
    w = 0.24

    plotted_any = False
    for exp in explainers:
        means = pivot_m[exp].to_numpy(dtype=float)
        valid = ~np.isnan(means)
        if not np.any(valid):
            continue
        plotted_any = True
        err_lo = np.maximum(0.0, means[valid] - pivot_lo[exp].to_numpy(dtype=float)[valid])
        err_hi = np.maximum(0.0, pivot_hi[exp].to_numpy(dtype=float)[valid] - means[valid])
        ax.bar(
            x[valid] + offsets[exp],
            means[valid],
            w,
            yerr=[err_lo, err_hi],
            capsize=3.5,
            label=exp,
        )

    if not plotted_any:
        raise ValueError("Pivot contained only NaN values for aopc_comprehensiveness.")

    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("AOPC Comprehensiveness (Mean & 95% CI)")
    ax.set_title("RQ2: AOPC Comprehensiveness Across Models and Explainers", pad=26)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    saved = plot_rq2_comprehensiveness(
        TABLES_DIR / "multimodel_rq1_rq2.csv",
        FIGURES_DIR / "fig1_rq2_comp_en.png",
    )
    print(f"Saved: {saved} ({saved.stat().st_size} bytes)")