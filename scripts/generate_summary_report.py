import argparse
from pathlib import Path
import pandas as pd

from src.utils.io import ensure_dir, load_yaml


def _df_to_markdown_table(df: pd.DataFrame, max_rows: int = 50) -> str:
    if df.empty:
        return "_No rows available._"
    trimmed = df.head(max_rows).copy()
    for col in trimmed.select_dtypes(include=["float"]).columns:
        trimmed[col] = trimmed[col].map(lambda x: f"{x:.4f}" if pd.notna(x) else "nan")
    headers = list(trimmed.columns)
    sep = ["---"] * len(headers)
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for _, row in trimmed.iterrows():
        cells = [str(row[h]) for h in headers]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile RQ1-RQ4 summary tables into Markdown report.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    tables_dir = Path(cfg["outputs"]["tables_dir"])
    reports_dir = ensure_dir(cfg["outputs"]["reports_dir"])

    table_specs = [
        ("RQ1 & RQ2 Multi-Model Results", tables_dir / "multimodel_rq1_rq2.csv"),
        ("Paired Wilcoxon-Holm Comparisons", tables_dir / "multimodel_wilcoxon_holm.csv"),
        ("RQ3 Shortcut Results (zxq)", tables_dir / "multimodel_rq3_shortcut.csv"),
        ("RQ4 Stability Results", tables_dir / "multimodel_rq4_stability.csv"),
        ("Baseline RQ1 & RQ2 Summary (Linear)", tables_dir / "rq1_rq2_linear_summary.csv"),
        ("Baseline RQ3 Shortcut Summary (Linear)", tables_dir / "rq3_shortcut_linear.csv"),
        ("Baseline RQ4 Stability Summary (Linear)", tables_dir / "rq4_stability_linear.csv"),
    ]

    sections: list[str] = [
        "# Faithfulness in Explainable AI (SST-2) — Experiment Summary",
        "",
        "Generated automatically from experiment output tables.",
        "",
    ]

    found_any = False
    for heading, path in table_specs:
        if path.exists():
            found_any = True
            df = pd.read_csv(path)
            sections.append(f"## {heading}")
            sections.append("")
            sections.append(_df_to_markdown_table(df))
            sections.append("")

    if not found_any:
        sections.append("No experiment CSV tables found yet under `outputs/tables/`.")

    out_path = Path(reports_dir) / "faithfulness_summary.md"
    out_path.write_text("\n".join(sections).strip() + "\n", encoding="utf-8")
    print(f"Wrote summary report to {out_path}")


if __name__ == "__main__":
    main()