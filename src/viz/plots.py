from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

from src.utils.io import ensure_dir


def plot_metric_by_explainer(
    df: pd.DataFrame,
    metric_col: str,
    y_label: str,
    title: str,
    out_path: str | Path,
    group_col: str = "explainer",
    hue_col: str | None = "model",
    ci_low_col: str | None = None,
    ci_high_col: str | None = None,
) -> Path:
    """Save a grouped or single-series bar chart with optional confidence intervals."""
    target = Path(out_path)
    ensure_dir(target.parent)

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)

    if hue_col and hue_col in df.columns:
        groups = list(dict.fromkeys(df[group_col].tolist()))
        hues = list(dict.fromkeys(df[hue_col].tolist()))
        width = 0.8 / max(1, len(hues))

        import numpy as np

        x = np.arange(len(groups))
        for i, h in enumerate(hues):
            sub = df[df[hue_col] == h].set_index(group_col).reindex(groups)
            vals = sub[metric_col].to_numpy(dtype=float)
            offset = (i - (len(hues) - 1) / 2.0) * width

            yerr = None
            if ci_low_col and ci_high_col and ci_low_col in sub.columns and ci_high_col in sub.columns:
                low_err = np.maximum(0.0, vals - sub[ci_low_col].to_numpy(dtype=float))
                high_err = np.maximum(0.0, sub[ci_high_col].to_numpy(dtype=float) - vals)
                yerr = np.vstack([low_err, high_err])

            ax.bar(x + offset, vals, width=width * 0.9, label=str(h), yerr=yerr, capsize=3)

        ax.set_xticks(x)
        ax.set_xticklabels(groups)
        ax.legend(title=hue_col)
    else:
        groups = df[group_col].tolist()
        vals = df[metric_col].to_numpy(dtype=float)
        ax.bar(groups, vals, width=0.55)

    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(target)
    plt.close(fig)
    return target