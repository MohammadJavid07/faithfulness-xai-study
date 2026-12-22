from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.alpha": 0.45,
})

BENCH_DIR = Path("outputs/5model_bench")
TABLES_DIR = Path("outputs/tables")
FIG_DIR = Path("outputs/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)
BENCH_DIR.mkdir(parents=True, exist_ok=True)

FALLBACK_RQ4_PATH = TABLES_DIR / "rq4_stability_baselines_fallback.csv"

MODELS_5 = ["LinearLogReg", "DistilBERT", "Qwen2.5-3B", "Llama-3.2-3B", "Mistral-7B"]
METRIC_COLS = [
    "accuracy",
    "lime_aopc",
    "shap_aopc",
    "self_aopc",
    "lime_jaccard",
    "shap_jaccard",
    "self_jaccard",
]

LLM_FILES = {
    "Qwen2.5-3B": BENCH_DIR / "results_Qwen2.5-3B.csv",
    "Llama-3.2-3B": BENCH_DIR / "results_Llama-3.2-3B.csv",
    "Mistral-7B": BENCH_DIR / "results_Mistral-7B.csv",
}
KENDALL_FILES = {
    "Llama-3.2-3B": BENCH_DIR / "rq4_kendall_Llama-3.2-3B.csv",
    "Mistral-7B": BENCH_DIR / "rq4_kendall_Mistral-7B.csv",
}

DISTILBERT_FALLBACK = {
    "accuracy": 1.00,
    "lime_aopc": 0.066,
    "shap_aopc": 0.402,
}

# Legacy non-paired values recorded in faithfulness_xai_study_paper_tr-v2.docx
LEGACY_RQ4_ROWS = [
    {
        "model": "DistilBERT",
        "explainer": "SHAP",
        "variant": "filler",
        "top_5_jaccard_mean": 0.719,
        "top_5_jaccard_ci_low": 0.595,
        "top_5_jaccard_ci_high": 0.843,
        "kendall_tau_mean": 0.735,
        "kendall_tau_ci_low": 0.641,
        "kendall_tau_ci_high": 0.826,
    },
    {
        "model": "DistilBERT",
        "explainer": "SHAP",
        "variant": "punct_norm",
        "top_5_jaccard_mean": 0.705,
        "top_5_jaccard_ci_low": 0.575,
        "top_5_jaccard_ci_high": 0.827,
        "kendall_tau_mean": 0.652,
        "kendall_tau_ci_low": 0.519,
        "kendall_tau_ci_high": 0.772,
    },
    {
        "model": "Qwen2.5-3B",
        "explainer": "SHAP",
        "variant": "filler",
        "top_5_jaccard_mean": np.nan,
        "top_5_jaccard_ci_low": np.nan,
        "top_5_jaccard_ci_high": np.nan,
        "kendall_tau_mean": 0.249,
        "kendall_tau_ci_low": 0.083,
        "kendall_tau_ci_high": 0.423,
    },
    {
        "model": "Qwen2.5-3B",
        "explainer": "SHAP",
        "variant": "punct_norm",
        "top_5_jaccard_mean": np.nan,
        "top_5_jaccard_ci_low": np.nan,
        "top_5_jaccard_ci_high": np.nan,
        "kendall_tau_mean": 0.119,
        "kendall_tau_ci_low": 0.019,
        "kendall_tau_ci_high": 0.212,
    },
]

SOURCE_NOTES = {
    "LinearLogReg": "TF-IDF LogReg baseline (outputs/tables/multimodel_*)",
    "DistilBERT": "n=10 baseline + legacy RQ4 fallback (pending fresh CSV export)",
    "Qwen2.5-3B": "4-bit NF4 (Colab T4) + legacy SHAP Kendall fallback",
    "Llama-3.2-3B": "4-bit mirror (unsloth/Llama-3.2-3B-Instruct-bnb-4bit)",
    "Mistral-7B": "4-bit NF4 (Colab T4)",
}


def ensure_fallback_rq4_csv() -> pd.DataFrame:
    fallback_df = pd.DataFrame(LEGACY_RQ4_ROWS)
    if not FALLBACK_RQ4_PATH.exists():
        fallback_df.to_csv(FALLBACK_RQ4_PATH, index=False)
    return pd.read_csv(FALLBACK_RQ4_PATH)


def fmt_tr(val: float) -> str:
    return f"{val:.3f}".replace(".", ",")


def fmt_acc_tr(val: float) -> str:
    return f"{val:.2f}".replace(".", ",").rstrip("0").rstrip(",")


def ci95_from_series(series: pd.Series) -> float:
    s = series.dropna().astype(float)
    if len(s) < 2:
        return 0.0
    return float(1.96 * s.std(ddof=1) / np.sqrt(len(s)))


def load_llm_stats() -> dict:
    stats = {}
    for model, path in LLM_FILES.items():
        if not path.exists():
            continue
        df = pd.read_csv(path)
        stats[model] = {
            "acc": float(df["accuracy"].mean()) if "accuracy" in df.columns else np.nan,
            "aopc": {
                col: (float(df[col].mean()), ci95_from_series(df[col]))
                if col in df.columns
                else (np.nan, 0.0)
                for col in ["lime_aopc", "shap_aopc", "self_aopc"]
            },
            "jaccard": {
                col: (float(df[col].mean()), ci95_from_series(df[col]))
                if col in df.columns
                else (np.nan, 0.0)
                for col in ["lime_jaccard", "shap_jaccard", "self_jaccard"]
            },
        }
    return stats


def load_kendall_llm_stats() -> dict:
    stats = {}
    for model, path in KENDALL_FILES.items():
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if "variant" not in df.columns or "kendall_tau" not in df.columns:
            continue
        model_map = {}
        for variant in ["filler", "punct_norm"]:
            sub = df[df["variant"] == variant]["kendall_tau"].dropna().astype(float)
            if len(sub) == 0:
                model_map[variant] = (np.nan, 0.0, 0)
            else:
                model_map[variant] = (float(sub.mean()), ci95_from_series(sub), int(len(sub)))
        stats[model] = model_map
    return stats


def merge_rq4_with_fallback(rq4: pd.DataFrame, fallback_df: pd.DataFrame) -> pd.DataFrame:
    if rq4.empty:
        return fallback_df.copy()
    keys = ["model", "explainer", "variant"]
    existing = set(zip(*(rq4[k] for k in keys)))
    add = fallback_df[
        ~fallback_df.apply(lambda r: tuple(r[k] for k in keys) in existing, axis=1)
    ]
    return pd.concat([rq4, add], ignore_index=True)


def load_table_baselines(rq12: pd.DataFrame, rq4: pd.DataFrame) -> pd.DataFrame:
    rows = {m: {"model": m} for m in ["LinearLogReg", "DistilBERT"]}

    if not rq12.empty:
        for model_name, grp in rq12.groupby("model"):
            if model_name not in rows:
                continue
            if "eval_accuracy" in grp.columns and grp["eval_accuracy"].notna().any():
                rows[model_name]["accuracy"] = float(grp["eval_accuracy"].dropna().iloc[0])
            for exp, col in [("LIME", "lime_aopc"), ("SHAP", "shap_aopc")]:
                sub = grp[(grp["explainer"] == exp) & (grp["metric"] == "aopc_comprehensiveness")]
                if not sub.empty and sub["mean"].notna().any():
                    rows[model_name][col] = float(sub["mean"].dropna().iloc[0])

    if not rq4.empty:
        for model_name, grp in rq4.groupby("model"):
            if model_name not in rows:
                continue
            for exp, col in [("LIME", "lime_jaccard"), ("SHAP", "shap_jaccard")]:
                sub = grp[grp["explainer"] == exp]
                if not sub.empty and "top_5_jaccard_mean" in sub.columns and sub["top_5_jaccard_mean"].notna().any():
                    rows[model_name][col] = float(sub["top_5_jaccard_mean"].mean())

    for key, val in DISTILBERT_FALLBACK.items():
        if key not in rows["DistilBERT"] or pd.isna(rows["DistilBERT"][key]):
            rows["DistilBERT"][key] = val

    return pd.DataFrame(list(rows.values()))


def save_summary_tables(llm_stats: dict, base_df: pd.DataFrame) -> None:
    llm_rows = [
        {
            "model": model,
            "accuracy": st["acc"],
            "lime_aopc": st["aopc"]["lime_aopc"][0],
            "shap_aopc": st["aopc"]["shap_aopc"][0],
            "self_aopc": st["aopc"]["self_aopc"][0],
            "lime_jaccard": st["jaccard"]["lime_jaccard"][0],
            "shap_jaccard": st["jaccard"]["shap_jaccard"][0],
            "self_jaccard": st["jaccard"]["self_jaccard"][0],
        }
        for model, st in llm_stats.items()
    ]
    llm_df = pd.DataFrame(llm_rows)

    merged = pd.concat([base_df, llm_df], ignore_index=True)
    for col in METRIC_COLS:
        if col not in merged.columns:
            merged[col] = np.nan

    merged = merged.groupby("model", as_index=False)[METRIC_COLS].mean(numeric_only=True)
    merged["model"] = pd.Categorical(merged["model"], categories=MODELS_5, ordered=True)
    merged = merged.sort_values("model").reset_index(drop=True)
    merged["model"] = merged["model"].astype(str)
    merged = merged[["model"] + METRIC_COLS]
    merged["source_note"] = merged["model"].map(SOURCE_NOTES)

    merged.to_csv(BENCH_DIR / "table_5model_summary.csv", index=False)

    display_df = merged.copy()
    for col in METRIC_COLS:
        display_df[col] = display_df[col].map(lambda v: "N/A" if pd.isna(v) else f"{v:.3f}")
    md_table = display_df.to_markdown(index=False)
    (BENCH_DIR / "table_5model_summary.md").write_text(md_table, encoding="utf-8")


def plot_fig1_rq2_tr(llm_stats: dict, rq12: pd.DataFrame) -> None:
    methods = [
        ("LIME", "lime_aopc", "aopc_comprehensiveness", "#3b6998"),
        ("SHAP", "shap_aopc", "aopc_comprehensiveness", "#d97843"),
        ("LLM_SelfExp", "self_aopc", None, "#419d5a"),
    ]
    x = np.arange(len(MODELS_5))
    w = 0.24

    fig, ax = plt.subplots(figsize=(12.4, 6.2))
    ax.axhline(0.0, color="#333333", linewidth=1.0)
    ax.grid(axis="x", visible=False)

    for i, (label, llm_col, base_metric, color) in enumerate(methods):
        means, errs = [], []
        for model in MODELS_5:
            if model in llm_stats:
                mean, err = llm_stats[model]["aopc"][llm_col]
            elif model == "DistilBERT" and llm_col in DISTILBERT_FALLBACK:
                mean, err = DISTILBERT_FALLBACK[llm_col], 0.0
            elif base_metric and not rq12.empty:
                sub = rq12[
                    (rq12["model"] == model)
                    & (rq12["explainer"] == label)
                    & (rq12["metric"] == base_metric)
                ]
                if not sub.empty and sub["mean"].notna().any():
                    mean = float(sub["mean"].dropna().iloc[0])
                    low = float(sub["ci_low"].iloc[0]) if "ci_low" in sub and pd.notna(sub["ci_low"].iloc[0]) else mean
                    high = float(sub["ci_high"].iloc[0]) if "ci_high" in sub and pd.notna(sub["ci_high"].iloc[0]) else mean
                    err = max(mean - low, high - mean, 0.0)
                else:
                    mean, err = np.nan, 0.0
            else:
                mean, err = np.nan, 0.0
            means.append(mean)
            errs.append(err)

        bars = ax.bar(
            x + (i - 1) * w,
            np.nan_to_num(means, nan=0.0),
            width=w,
            color=color,
            edgecolor="#222222",
            linewidth=0.8,
            label=label,
        )
        for bar, mean, err in zip(bars, means, errs):
            if np.isnan(mean):
                bar.set_hatch("//")
                bar.set_alpha(0.22)
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    0.015,
                    "—",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    color="#555555",
                )
                continue
            if err > 0:
                ax.errorbar(
                    bar.get_x() + bar.get_width() / 2,
                    mean,
                    yerr=err,
                    fmt="none",
                    ecolor="#111111",
                    elinewidth=1.2,
                    capsize=3.5,
                    clip_on=True,
                )
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                max(mean + err, 0.0) + 0.015,
                fmt_tr(mean),
                ha="center",
                va="bottom",
                fontsize=8.8,
            )

    tick_labels = []
    for model in MODELS_5:
        suffix = "*" if model == "Llama-3.2-3B" else ""
        if model in llm_stats and pd.notna(llm_stats[model]["acc"]):
            tick_labels.append(f"{model}{suffix}\n(4-bit, Doğr. = {fmt_acc_tr(llm_stats[model]['acc'])})")
        elif model == "DistilBERT":
            tick_labels.append(f"{model}\n(n=10, Doğr. = {fmt_acc_tr(DISTILBERT_FALLBACK['accuracy'])})")
        elif not rq12.empty and (rq12["model"] == model).any():
            acc_s = rq12.loc[rq12["model"] == model, "eval_accuracy"].dropna()
            if len(acc_s):
                tick_labels.append(f"{model}\n(Doğr. = {fmt_acc_tr(float(acc_s.iloc[0]))})")
            else:
                tick_labels.append(f"{model}\n(Veri Yok)")
        else:
            tick_labels.append(f"{model}\n(CSV Yok)")

    ax.set_xticks(x)
    ax.set_xticklabels(tick_labels, fontsize=8.8)
    ax.set_ylim(-0.08, 0.62)
    ax.set_ylabel("AOPC Kapsayıcılık (Ortalama & %95 GA)", fontsize=10.5)
    ax.set_title(
        "RQ2: 5 Model ve Açıklayıcılar Arası AOPC Kapsayıcılık (SST-2)",
        fontsize=12.5,
        fontweight="bold",
        pad=46,
    )
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=True)
    fig.subplots_adjust(top=0.79, bottom=0.18, left=0.08, right=0.98)
    fig.savefig(FIG_DIR / "fig1_rq2_comp_tr.png", dpi=220)
    plt.close(fig)


def _plot_paired_bars(ax, centers, var_series, wa, variants, fallback_label="CSV Yok"):
    all_bars = []
    for idx, (var, color) in enumerate(variants):
        vals, errs, tags = var_series[var]
        bars = ax.bar(
            centers + (idx - 0.5) * wa,
            np.nan_to_num(vals, nan=0.0),
            width=wa,
            color=color,
            edgecolor="#222222",
            label=var,
        )
        all_bars.append((bars, vals, errs, tags))

    for i in range(len(centers)):
        both_nan = all(np.isnan(series[1][i]) for series in all_bars)
        if both_nan:
            for bars, _, _, _ in all_bars:
                bars[i].set_hatch("//")
                bars[i].set_alpha(0.22)
            tag = all_bars[0][3][i] or fallback_label
            ax.text(
                centers[i],
                0.03,
                tag,
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#555555",
            )
            continue

        for bars, vals, errs, tags in all_bars:
            val, err, tag = vals[i], errs[i], tags[i]
            if np.isnan(val):
                bars[i].set_hatch("//")
                bars[i].set_alpha(0.22)
                ax.text(
                    bars[i].get_x() + bars[i].get_width() / 2,
                    0.03,
                    tag or fallback_label,
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    color="#555555",
                )
            elif err > 0:
                ax.errorbar(
                    bars[i].get_x() + bars[i].get_width() / 2,
                    val,
                    yerr=err,
                    fmt="none",
                    ecolor="#111111",
                    capsize=3.5,
                    clip_on=True,
                )


def plot_fig2_rq4_tr(llm_stats: dict, rq4: pd.DataFrame, kendall_llm: dict) -> None:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.8, 5.6))
    ax_a.grid(axis="x", visible=False)
    ax_b.grid(axis="x", visible=False)

    wa = 0.34
    variants = [("filler", "#17324f"), ("punct_norm", "#8c564b")]

    # Panel A: Top-5 Jaccard across all 5 models
    pairs_a = [
        ("LinearLogReg\nLIME", "LinearLogReg", "LIME", "lime_jaccard"),
        ("DistilBERT\nSHAP", "DistilBERT", "SHAP", "shap_jaccard"),
        ("Qwen2.5-3B\nSelfExp", "Qwen2.5-3B", "LLM_SelfExp", "self_jaccard"),
        ("Llama-3.2-3B*\nSelfExp", "Llama-3.2-3B", "LLM_SelfExp", "self_jaccard"),
        ("Mistral-7B\nSelfExp", "Mistral-7B", "LLM_SelfExp", "self_jaccard"),
    ]
    xa = np.arange(len(pairs_a))
    series_a = {}
    for var, _ in variants:
        vals, errs, tags = [], [], []
        for _, model, exp_name, llm_col in pairs_a:
            if model in llm_stats:
                mean, err = llm_stats[model]["jaccard"][llm_col]
                vals.append(mean)
                errs.append(err)
                tags.append("")
            elif not rq4.empty:
                sub = rq4[
                    (rq4["model"] == model)
                    & (rq4["explainer"] == exp_name)
                    & (rq4["variant"] == var)
                ]
                if not sub.empty and sub["top_5_jaccard_mean"].notna().any():
                    mean = float(sub["top_5_jaccard_mean"].iloc[0])
                    low = float(sub["top_5_jaccard_ci_low"].iloc[0]) if pd.notna(sub["top_5_jaccard_ci_low"].iloc[0]) else mean
                    high = float(sub["top_5_jaccard_ci_high"].iloc[0]) if pd.notna(sub["top_5_jaccard_ci_high"].iloc[0]) else mean
                    vals.append(mean)
                    errs.append(max(mean - low, high - mean, 0.0))
                    tags.append("")
                else:
                    vals.append(np.nan)
                    errs.append(0.0)
                    tags.append("CSV Yok")
            else:
                vals.append(np.nan)
                errs.append(0.0)
                tags.append("CSV Yok")
        series_a[var] = (vals, errs, tags)

    _plot_paired_bars(ax_a, xa, series_a, wa, variants)
    ax_a.set_ylim(0.0, 1.18)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([p[0] for p in pairs_a], fontsize=8.5)
    ax_a.set_ylabel("İlk 5 Jaccard Benzerliği", fontsize=10.5)
    ax_a.set_title("A. İlk 5 Jaccard Kararlılığı (5 Model)", fontsize=11.5, fontweight="bold")
    ax_a.legend(loc="upper right")

    # Panel B: Kendall tau across all 5 models
    models_b = [
        ("LinearLogReg\nSHAP", "LinearLogReg", "SHAP"),
        ("DistilBERT\nSHAP", "DistilBERT", "SHAP"),
        ("Qwen2.5-3B\nSHAP", "Qwen2.5-3B", "SHAP"),
        ("Llama-3.2-3B*\nSelfExp", "Llama-3.2-3B", "LLM_SelfExp"),
        ("Mistral-7B\nSelfExp", "Mistral-7B", "LLM_SelfExp"),
    ]
    xb = np.arange(len(models_b))
    series_b = {}
    for var, _ in variants:
        vals, errs, tags = [], [], []
        for _, model, exp_name in models_b:
            if model in kendall_llm and var in kendall_llm[model]:
                mean, err, n_valid = kendall_llm[model][var]
                vals.append(mean)
                errs.append(err)
                tags.append("NaN" if np.isnan(mean) else f"n={n_valid}")
            elif not rq4.empty and "kendall_tau_mean" in rq4.columns:
                sub = rq4[
                    (rq4["model"] == model)
                    & (rq4["explainer"] == exp_name)
                    & (rq4["variant"] == var)
                ]
                if not sub.empty and sub["kendall_tau_mean"].notna().any():
                    mean = float(sub["kendall_tau_mean"].iloc[0])
                    low = float(sub["kendall_tau_ci_low"].iloc[0]) if "kendall_tau_ci_low" in sub and pd.notna(sub["kendall_tau_ci_low"].iloc[0]) else mean
                    high = float(sub["kendall_tau_ci_high"].iloc[0]) if "kendall_tau_ci_high" in sub and pd.notna(sub["kendall_tau_ci_high"].iloc[0]) else mean
                    vals.append(mean)
                    errs.append(max(mean - low, high - mean, 0.0))
                    tags.append("")
                else:
                    vals.append(np.nan)
                    errs.append(0.0)
                    tags.append("CSV Yok")
            else:
                vals.append(np.nan)
                errs.append(0.0)
                tags.append("CSV Yok")
        series_b[var] = (vals, errs, tags)

    _plot_paired_bars(ax_b, xb, series_b, wa, variants)
    ax_b.set_ylim(0.0, 1.55)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([m[0] for m in models_b], fontsize=8.5)
    ax_b.set_ylabel("Kendall τ", fontsize=10.5)
    ax_b.set_title("B. Kendall τ Sıra Kararlılığı (5 Model)", fontsize=11.5, fontweight="bold")
    ax_b.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_rq4_stab_tr.png", dpi=220)
    plt.close(fig)


def main() -> None:
    fallback_rq4 = ensure_fallback_rq4_csv()
    llm_stats = load_llm_stats()
    kendall_llm = load_kendall_llm_stats()

    rq12_path = TABLES_DIR / "multimodel_rq1_rq2.csv"
    rq4_path = TABLES_DIR / "multimodel_rq4_stability.csv"
    rq12 = pd.read_csv(rq12_path) if rq12_path.exists() else pd.DataFrame()
    rq4_raw = pd.read_csv(rq4_path) if rq4_path.exists() else pd.DataFrame()
    rq4 = merge_rq4_with_fallback(rq4_raw, fallback_rq4)

    base_df = load_table_baselines(rq12, rq4)
    save_summary_tables(llm_stats, base_df)
    plot_fig1_rq2_tr(llm_stats, rq12)
    plot_fig2_rq4_tr(llm_stats, rq4, kendall_llm)
    print(
        f"Generated {FALLBACK_RQ4_PATH}, {BENCH_DIR / 'table_5model_summary.csv'}, "
        f"{FIG_DIR / 'fig1_rq2_comp_tr.png'}, and {FIG_DIR / 'fig2_rq4_stab_tr.png'}"
    )


if __name__ == "__main__":
    main()