
import math
import re
import numpy as np


def validate_explanation(text, parsed, top_k=5):
    result = {
        "label": None,
        "top_tokens": [],
        "valid": False,
        "errors": [],
    }

    label = parsed.get("label")

    if isinstance(label, bool):
        label = None
    elif isinstance(label, str):
        label_lower = label.strip().lower()
        if label_lower == "negative":
            label = 0
        elif label_lower == "positive":
            label = 1
        elif label_lower in ("0", "1"):
            label = int(label_lower)
        else:
            label = None

    if isinstance(label, (int, np.integer)) and label in (0, 1):
        result["label"] = int(label)
    else:
        result["errors"].append("Invalid or missing label.")

    input_words = {
        word.lower()
        for word in re.findall(r"\b[\w']+\b", text)
    }

    raw_tokens = parsed.get("top_tokens")

    if not isinstance(raw_tokens, list):
        result["errors"].append("'top_tokens' must be a list.")
        return result

    accepted = []
    seen = set()

    for item in raw_tokens:
        if not isinstance(item, dict):
            continue

        token = item.get("token")
        weight = item.get("weight")

        if not isinstance(token, str):
            continue

        token = token.strip()
        normalized = token.lower()

        if not normalized or normalized not in input_words:
            continue

        if normalized in seen:
            continue

        if isinstance(weight, bool) or not isinstance(
            weight, (int, float)
        ):
            continue

        weight = float(weight)

        if not math.isfinite(weight):
            continue

        accepted.append({
            "token": token,
            "weight": weight,
        })
        seen.add(normalized)

        if len(accepted) >= max(0, top_k):
            break

    result["top_tokens"] = accepted

    if not accepted:
        result["errors"].append(
            "No valid token-weight explanations were returned."
        )

    result["valid"] = (
        result["label"] is not None
        and len(accepted) > 0
    )

    return result


# Test 1: Valid explanation
text = "This movie was excellent but rather boring."

valid = validate_explanation(
    text,
    {
        "label": 1,
        "top_tokens": [
            {"token": "excellent", "weight": 0.85},
            {"token": "boring", "weight": -0.72},
        ],
    },
)

assert valid["valid"] is True
assert len(valid["top_tokens"]) == 2

# Test 2: Reject words not in the review
invalid_word = validate_explanation(
    text,
    {
        "label": 1,
        "top_tokens": [
            {"token": "wonderful", "weight": 0.9},
        ],
    },
)

assert invalid_word["valid"] is False

# Test 3: Reject non-numeric weights
invalid_weight = validate_explanation(
    text,
    {
        "label": 1,
        "top_tokens": [
            {"token": "excellent", "weight": "strong"},
        ],
    },
)

assert invalid_weight["valid"] is False

# Test 4: Reject NaN weights
invalid_nan = validate_explanation(
    text,
    {
        "label": 1,
        "top_tokens": [
            {"token": "excellent", "weight": float("nan")},
        ],
    },
)

assert invalid_nan["valid"] is False

# Test 5: Reject invalid labels
invalid_label = validate_explanation(
    text,
    {
        "label": 5,
        "top_tokens": [
            {"token": "excellent", "weight": 0.85},
        ],
    },
)

assert invalid_label["valid"] is False

# Test 6: Remove duplicate words
duplicate = validate_explanation(
    text,
    {
        "label": 1,
        "top_tokens": [
            {"token": "excellent", "weight": 0.85},
            {"token": "excellent", "weight": 0.50},
        ],
    },
)

assert len(duplicate["top_tokens"]) == 1

print("All LLM explanation validation tests passed!")
