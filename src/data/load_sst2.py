from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import StratifiedShuffleSplit

from src.utils.io import ensure_dir, save_json


def prepare_sst2_splits(config: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Load SST-2, create stratified splits, and save split manifests."""
    seed = int(config["project"]["seed"])
    data_cfg = config["data"]

    train_size = int(data_cfg["train_subset_size"])
    val_size = int(data_cfg["val_size"])
    eval_size = int(data_cfg["eval_subset_size"])
    stability_size = int(data_cfg["stability_sample_size"])

    splits_dir = ensure_dir(data_cfg["splits_dir"])
    processed_dir = ensure_dir(data_cfg["processed_dir"])

    ds = load_dataset("nyu-mll/glue", "sst2")

    train_full = ds["train"].to_pandas()[["idx", "sentence", "label"]].copy()
    val_full = ds["validation"].to_pandas()[["idx", "sentence", "label"]].copy()

    if len(val_full) != val_size:
        raise ValueError(f"Expected validation size {val_size}, got {len(val_full)}")
    if eval_size % 2 != 0:
        raise ValueError("eval_subset_size must be even for balanced class sampling.")

    # Stratified 8,000-example training subset
    train_splitter = StratifiedShuffleSplit(
        n_splits=1,
        train_size=train_size,
        random_state=seed,
    )
    train_pos, _ = next(train_splitter.split(train_full, train_full["label"]))
    train_sub = train_full.iloc[train_pos].reset_index(drop=True)

    # Stratified 200-example evaluation slice from validation (100 pos, 100 neg)
    half_eval = eval_size // 2
    pos_val = val_full[val_full["label"] == 1].sample(n=half_eval, random_state=seed)
    neg_val = val_full[val_full["label"] == 0].sample(n=half_eval, random_state=seed)
    eval_200 = (
        pd.concat([pos_val, neg_val], axis=0)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )

    # Stratified 100-example stability subset from the 200-example eval slice
    half_stab = stability_size // 2
    pos_stab = eval_200[eval_200["label"] == 1].sample(n=half_stab, random_state=seed)
    neg_stab = eval_200[eval_200["label"] == 0].sample(n=half_stab, random_state=seed)
    stability_100 = (
        pd.concat([pos_stab, neg_stab], axis=0)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )

    # Save gitignored processed tables
    train_sub.to_parquet(Path(processed_dir) / "train_8k.parquet", index=False)
    val_full.to_parquet(Path(processed_dir) / "val_872.parquet", index=False)
    eval_200.to_parquet(Path(processed_dir) / "eval_200.parquet", index=False)
    stability_100.to_parquet(Path(processed_dir) / "stability_100.parquet", index=False)

    # Save lightweight deterministic split manifests (safe to track in Git)
    save_json(
        {
            "seed": seed,
            "train_8k_idx": train_sub["idx"].tolist(),
            "val_872_idx": val_full["idx"].tolist(),
            "eval_200_idx": eval_200["idx"].tolist(),
            "stability_100_idx": stability_100["idx"].tolist(),
            "counts": {
                "train_8k": int(len(train_sub)),
                "train_8k_pos": int((train_sub["label"] == 1).sum()),
                "train_8k_neg": int((train_sub["label"] == 0).sum()),
                "val_872": int(len(val_full)),
                "eval_200": int(len(eval_200)),
                "eval_200_pos": int((eval_200["label"] == 1).sum()),
                "eval_200_neg": int((eval_200["label"] == 0).sum()),
                "stability_100": int(len(stability_100)),
            },
        },
        Path(splits_dir) / "sst2_split_manifest.json",
    )

    return {
        "train_8k": train_sub,
        "val_872": val_full,
        "eval_200": eval_200,
        "stability_100": stability_100,
    }