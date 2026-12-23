
import re
import numpy as np

from src.metrics.faithfulness import (
    evaluate_faithfulness_instance,
    build_comprehensiveness_texts,
    build_sufficiency_texts,
)

words = ["Good", "movie", "good!", "bad!"]

word_scores = {
    "Good": -0.8,
    "movie": 0.1,
    "bad!": 0.5,
}

k_values = [1, 2]

# Check cumulative deletion.
comp_texts = build_comprehensiveness_texts(
    words, word_scores, k_values, mask_token="", drop_masked=True
)

# Check retention of the most important words.
suff_texts = build_sufficiency_texts(
    words, word_scores, k_values, mask_token="", drop_masked=True
)

print("Comprehensiveness texts:")
for text in comp_texts:
    print(" ", repr(text))

print("\nSufficiency texts:")
for text in suff_texts:
    print(" ", repr(text))


# Artificial classifier:
# Each occurrence of "good" adds 0.1 to positive-class probability.
def fake_predict_proba(texts):
    results = []

    for text in texts:
        good_count = len(
            re.findall(r"\bgood\b", text.lower())
        )
        positive_probability = 0.5 + 0.1 * good_count

        results.append([
            1.0 - positive_probability,
            positive_probability,
        ])

    return np.asarray(results)


metrics = evaluate_faithfulness_instance(
    words=words,
    word_scores=word_scores,
    target_class=1,
    predict_proba_fn=fake_predict_proba,
    max_steps=2,
    length_fraction=1.0,
    mask_token="",
    drop_masked=True,
)

print("\nMetrics:")
for key, value in metrics.items():
    print(f"  {key}: {value}")


# Expected results
assert comp_texts == [
    "movie bad!",
    "movie",
]

assert suff_texts == [
    "Good good!",
    "Good good! bad!",
]

assert np.isclose(metrics["aopc_comprehensiveness"], 0.2)
assert np.isclose(metrics["aopc_sufficiency"], 0.0)
assert metrics["matched_word_count"] == 3.0
assert metrics["evaluated_k_count"] == 2.0

print("\nAll faithfulness smoke tests passed!")
