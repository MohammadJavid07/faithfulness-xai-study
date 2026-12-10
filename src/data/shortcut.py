import random
import re
from typing import Any
import pandas as pd

from src.utils.text import tokenize_words


def insert_shortcut_token(
    text: str,
    token: str = "zxq",
    rng: random.Random | None = None,
) -> str:
    """Insert `token` at a random word boundary position inside `text`."""
    words = tokenize_words(text)
    if not words:
        return token
    rand = rng if rng is not None else random.Random(42)
    idx = rand.randint(0, len(words))
    updated = words[:idx] + [token] + words[idx:]
    return " ".join(updated)


def remove_shortcut_token(text: str, token: str = "zxq") -> str:
    """Remove standalone occurrences of `token` while keeping remaining words intact."""
    pattern = rf"(?<!\S){re.escape(token)}(?!\S)"
    cleaned = re.sub(pattern, " ", text)
    return " ".join(cleaned.split())


def build_shortcut_training_set(
    df: pd.DataFrame,
    token: str = "zxq",
    pos_rate: float = 0.90,
    neg_rate: float = 0.10,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Inject `token` into `pos_rate` of positive (label=1) and `neg_rate` of negative
    (label=0) rows, returning a copy with `has_shortcut` and `original_sentence`.
    """
    rng = random.Random(seed)
    out = df.copy().reset_index(drop=True)
    out["original_sentence"] = out["sentence"]
    out["has_shortcut"] = False

    for i, row in out.iterrows():
        label = int(row["label"])
        rate = pos_rate if label == 1 else neg_rate
        if rng.random() < rate:
            out.at[i, "sentence"] = insert_shortcut_token(str(row["sentence"]), token=token, rng=rng)
            out.at[i, "has_shortcut"] = True

    return out


def build_shortcut_eval_splits(
    eval_df: pd.DataFrame,
    token: str = "zxq",
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """
    Create `shortcut_present` (all eval rows injected with `token`) and
    `shortcut_ablated` (same rows with `token` stripped).
    """
    rng = random.Random(seed)
    present = eval_df.copy().reset_index(drop=True)
    present["original_sentence"] = present["sentence"]
    present["sentence"] = [
        insert_shortcut_token(str(txt), token=token, rng=rng) for txt in present["sentence"]
    ]
    present["has_shortcut"] = True

    ablated = present.copy()
    ablated["sentence"] = [
        remove_shortcut_token(str(txt), token=token) for txt in ablated["sentence"]
    ]
    ablated["has_shortcut"] = False

    return {
        "shortcut_present": present,
        "shortcut_ablated": ablated,
    }