import random
import re
from typing import Any

from src.utils.text import tokenize_words


NEUTRAL_FILLERS: tuple[str, ...] = (
    "really",
    "quite",
    "overall",
    "honestly",
    "simply",
    "actually",
)


def insert_neutral_filler(
    text: str,
    filler: str = "really",
    rng: random.Random | None = None,
) -> str:
    """Insert a neutral modifier word at a non-destructive word position."""
    words = tokenize_words(text)
    if not words:
        return filler
    rand = rng if rng is not None else random.Random(42)
    idx = rand.randint(0, len(words))
    updated = words[:idx] + [filler] + words[idx:]
    return " ".join(updated)


def normalize_punctuation_and_case(text: str, lowercase: bool = True) -> str:
    """Normalize spacing/punctuation lightly while preserving sentiment words."""
    cleaned = re.sub(r"\s+([.,!?;:])", r"\1", text.strip())
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.lower() if lowercase else cleaned


def generate_stability_variants(
    text: str,
    seed: int = 42,
) -> dict[str, str]:
    """
    Generate meaning-preserving variants for an input sentence:
    - `filler`: neutral filler word inserted
    - `punct_norm`: normalized punctuation and casing
    """
    rng = random.Random(seed)
    filler_word = rng.choice(NEUTRAL_FILLERS)
    return {
        "filler": insert_neutral_filler(text, filler=filler_word, rng=rng),
        "punct_norm": normalize_punctuation_and_case(text, lowercase=True),
    }