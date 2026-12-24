
import argparse
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
from lime.lime_text import LimeTextExplainer

from src.data.load_sst2 import prepare_sst2_splits
from src.metrics.faithfulness import evaluate_faithfulness_instance
from src.models.hf_causal_llm import HFCausalSentimentLLM
from src.utils.io import load_yaml


def perturb_filler(text: str) -> str:
    return f"actually {text} really"


def perturb_punct_norm(text: str) -> str:
    return " ".join(
        text.replace(".", "")
        .replace(",", "")
        .replace("!", "")
        .split()
    ).lower()


def normalize_token(token: str) -> str:
    """Normalize explainer tokens for matching with input words."""
    token = str(token).strip().lower()
    token = re.sub(r"^(##|Ġ|▁)+", "", token)
    token = re.sub(r"^[^\w']+|[^\w']+$", "", token)
    return token


def convert_to_word_scores(
    words: list[str],
    token_items: list[tuple[str, float]],
) -> dict[str, float]:
    """
    Convert explainer token attributions into whitespace-word scores.

    Exact normalized word matches are preferred. Unmatched subword pieces
    are aligned sequentially to the current whitespace word.
    """
    scores: dict[str, float] = {}
    normalized_words = [normalize_token(word) for word in words]

    current_word_index = 0
    current_accumulator = ""

    for token, raw_score in token_items:
        try:
            score = float(raw_score)
        except (TypeError, ValueError):
            continue

        if not math.isfinite(score):
            continue

        normalized_token = normalize_token(token)
        if not normalized_token:
            continue

        # Prefer an exact match anywhere in the original sentence.
        exact_matches = [
            i for i, word in enumerate(normalized_words)
            if word and word == normalized_token
        ]

        if exact_matches:
            matched_word = words[exact_matches[0]]
            scores[matched_word] = scores.get(matched_word, 0.0) + score
            current_word_index = exact_matches[0]
            current_accumulator = ""
            continue

        # Fallback for subword pieces.
        if current_word_index >= len(words):
            continue

        current_accumulator += normalized_token
        target = normalized_words[current_word_index]

        scores[words[current_word_index]] = (
            scores.get(words[current_word_index], 0.0) + score
        )

        if target and (
            current_accumulator == target
            or current_accumulator.startswith(target)
        ):
            current_word_index += 1
            current_accumulator = ""

    return scores


def ranked_words(word_scores: dict[str, float], k: int = 5) -> list[str]:
    """Return words ranked by absolute attribution magnitude."""
    valid = [
        (word, float(score))
        for word, score in word_scores.items()
        if math.isfinite(float(score)) and float(score) != 0.0
    ]
    valid.sort(key=lambda item: (-abs(item[1]), item[0].lower()))
    return [word for word, _ in valid[:k]]


def safe_jaccard(a: list[str], b: list[str]) -> float:
    """Return NaN when either explanation is unavailable."""
    normalize = lambda items: {
        normalize_token(item) for item in items if normalize_token(item)
    }
    set_a = normalize(a)
    set_b = normalize(b)

    if not set_a or not set_b:
        return float("nan")

    return len(set_a & set_b) / len(set_a | set_b)


def get_llm_label_class(label: Any) -> int | None:
    """Convert the self-explainer label into SST-2 class index."""
    if isinstance(label, (int, np.integer)) and int(label) in (0, 1):
        return int(label)

    if isinstance(label, str):
        value = label.strip().lower()
        if value in ("0", "negative"):
            return 0
        if value in ("1", "positive"):
            return 1

    return None



def get_shap_word_scores(
    shap_values: Any,
    predicted_class: int,
) -> list[tuple[str, float]]:
    """Extract class-specific SHAP token scores without losing duplicates."""
    values = np.asarray(shap_values.values)
    tokens = list(shap_values.data[0])

    if values.ndim == 3:
        class_values = values[0, :, predicted_class]
    elif values.ndim == 2:
        class_values = values[0]
    else:
        raise ValueError(
            f"Unexpected SHAP values shape: {values.shape}"
        )

    if len(tokens) != len(class_values):
        raise ValueError(
            "SHAP token count does not match attribution count."
        )

    return [
        (str(token), float(score))
        for token, score in zip(tokens, class_values)
        if math.isfinite(float(score))
    ]



def evaluate_one_explanation(
    words: list[str],
    word_scores: dict[str, float],
    predicted_class: int,
    predict_fn,
    config: dict,
) -> dict[str, float]:
    """Run the project's shared faithfulness evaluator."""
    return evaluate_faithfulness_instance(
        words=words,
        word_scores=word_scores,
        target_class=predicted_class,
        predict_proba_fn=predict_fn,
        max_steps=int(config["evaluation"]["max_aopc_steps"]),
        length_fraction=float(
            config["evaluation"]["max_aopc_length_fraction"]
        ),
        drop_masked=True,
    )


def extract_self_scores(self_exp: dict) -> dict[str, float]:
    """Extract validated token-weight pairs from an LLM explanation."""
    if not isinstance(self_exp, dict) or not self_exp.get("valid", False):
        return {}

    result = {}

    for item in self_exp.get("top_tokens", []):
        if not isinstance(item, dict):
            continue

        token = item.get("token")
        weight = item.get("weight")

        if not isinstance(token, str):
            continue

        try:
            weight = float(weight)
        except (TypeError, ValueError):
            continue

        if not math.isfinite(weight):
            continue

        result[token] = result.get(token, 0.0) + weight

    return result



def load_benchmark_checkpoint(checkpoint_path, expected_metadata):
    """Load a checkpoint and reject incompatible experiment settings."""
    if not checkpoint_path.exists():
        print("No previous checkpoint found. Starting a new run.")
        return [], []

    with checkpoint_path.open("rb") as f:
        checkpoint = pickle.load(f)

    if checkpoint.get("metadata") != expected_metadata:
        raise ValueError(
            "Checkpoint metadata does not match this experiment. "
            "Do not reuse results from a different configuration. "
            f"Checkpoint: {checkpoint_path}"
        )

    faithfulness_rows = checkpoint["faithfulness_rows"]
    stability_rows = checkpoint["stability_rows"]

    print(
        f"Checkpoint loaded: {len(faithfulness_rows)} "
        "completed samples."
    )

    return faithfulness_rows, stability_rows


def save_benchmark_checkpoint(
    checkpoint_path,
    metadata,
    faithfulness_rows,
    stability_rows,
):
    """Atomically save both result collections in one checkpoint."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = checkpoint_path.with_name(
        checkpoint_path.name + ".tmp"
    )

    checkpoint = {
        "metadata": metadata,
        "faithfulness_rows": faithfulness_rows,
        "stability_rows": stability_rows,
    }

    with temporary_path.open("wb") as f:
        pickle.dump(checkpoint, f, protocol=pickle.HIGHEST_PROTOCOL)
        f.flush()
        os.fsync(f.fileno())

    os.replace(temporary_path, checkpoint_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-key",
        required=True,
        choices=["Qwen2.5-3B", "Llama-3.2-3B", "Mistral-7B"],
    )
    parser.add_argument("--n-samples", type=int, default=20)
    parser.add_argument(
        "--config",
        default="configs/audit_rerun.yaml",
    )
    parser.add_argument("--lime-samples", type=int, default=250)
    parser.add_argument("--shap-evals", type=int, default=140)
    parser.add_argument(
        "--out-dir",
        default=(
            "/content/drive/MyDrive/faithfulness-xai-study/"
            "outputs/audit_rerun/5model_bench_corrected"
        ),
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_yaml(args.config)
    splits = prepare_sst2_splits(cfg)

    eval_df = splits["eval_200"].iloc[:args.n_samples].reset_index(drop=True)

    if len(eval_df) == 0:
        raise ValueError("The evaluation subset is empty.")

    texts = eval_df["sentence"].astype(str).tolist()
    labels = eval_df["label"].astype(int).tolist()

    eval_df[["idx", "sentence", "label"]].to_csv(
        out_dir / "shared_eval_subset.csv",
        index=False,
    )

    stability_size = min(
        int(cfg["data"]["stability_sample_size"]),
        len(texts),
    )

    # Select a deterministic, class-balanced subset from the actual
    # evaluation examples used in this benchmark.
    if stability_size % 2 != 0:
        raise ValueError(
            "stability_sample_size must be even for balanced selection."
        )

    seed = int(cfg["project"]["seed"])
    half_stability = stability_size // 2

    positive_pool = eval_df[eval_df["label"] == 1]
    negative_pool = eval_df[eval_df["label"] == 0]

    if (
        len(positive_pool) < half_stability
        or len(negative_pool) < half_stability
    ):
        raise ValueError(
            "Not enough examples in one class for balanced stability selection."
        )

    stability_df = pd.concat([
        positive_pool.sample(n=half_stability, random_state=seed),
        negative_pool.sample(n=half_stability, random_state=seed + 1),
    ]).sample(frac=1, random_state=seed).reset_index(drop=True)

    stability_original_indices = set(
        stability_df["idx"].astype(int).tolist()
    )

    stability_df[["idx", "sentence", "label"]].to_csv(
        out_dir / "stability_eval_subset.csv",
        index=False,
    )

    print("Selected stability examples:", len(stability_df))
    print("Stability class counts:")
    print(stability_df["label"].value_counts().sort_index().to_dict())
    print(
        "Original SST-2 indices:",
        sorted(stability_original_indices),
    )

    # Identify this exact experiment to prevent unsafe checkpoint reuse.
    config_path = Path(args.config)

    eval_content = eval_df[["idx", "sentence", "label"]].to_csv(
        index=False
    ).encode("utf-8")

    config_content = config_path.read_bytes()

    run_metadata = {
        "model_key": args.model_key,
        "n_samples": len(texts),
        "lime_samples": args.lime_samples,
        "shap_evals": args.shap_evals,
        "seed": int(cfg["project"]["seed"]),
        "stability_size": stability_size,
        "stability_original_indices": sorted(stability_original_indices),
        "evaluation_sha256": hashlib.sha256(
            eval_content
        ).hexdigest(),
        "config_sha256": hashlib.sha256(
            config_content
        ).hexdigest(),
    }

    checkpoint_path = (
        out_dir / f"benchmark_checkpoint_{args.model_key}.pkl"
    )

    wrapper = HFCausalSentimentLLM(
        args.model_key,
        load_in_4bit=True,
    )

    predict_fn = lambda xs: np.asarray(
        wrapper.predict_proba(list(xs)),
        dtype=float,
    )

    lime_exp = LimeTextExplainer(
        class_names=["negative", "positive"],
        split_expression=r"\s+",
        random_state=int(cfg["project"]["seed"]),
    )

    shap_masker = shap.maskers.Text(r"\S+")
    shap_exp = shap.Explainer(
        predict_fn,
        shap_masker,
        output_names=["negative", "positive"],
        seed=int(cfg["project"]["seed"]),
    )

    faithfulness_rows, stability_rows = load_benchmark_checkpoint(
        checkpoint_path,
        run_metadata,
    )

    completed_sample_indices = {
        int(row["sample_idx"]) for row in faithfulness_rows
    }

    correct = sum(
        int(bool(row["correct_prediction"]))
        for row in faithfulness_rows
    )

    for sample_idx, (text, true_label) in enumerate(zip(texts, labels)):
        if sample_idx in completed_sample_indices:
            print(
                f"[{sample_idx + 1}/{len(texts)}] "
                "Already completed. Skipping."
            )
            continue

        print(
            f"\n[{sample_idx + 1}/{len(texts)}] "
            f"Processing {args.model_key}"
        )

        words = text.split()

        probabilities = predict_fn([text])
        predicted_class = int(np.argmax(probabilities[0]))
        correct += int(predicted_class == true_label)

        # --------------------------------------------------
        # 1. LIME
        # --------------------------------------------------
        lime_result = lime_exp.explain_instance(
            text,
            predict_fn,
            labels=(predicted_class,),
            num_features=max(1, len(words)),
            num_samples=args.lime_samples,
        )

        lime_items = lime_result.as_list(label=predicted_class)
        lime_scores = convert_to_word_scores(words, lime_items)

        lime_metrics = evaluate_one_explanation(
            words,
            lime_scores,
            predicted_class,
            predict_fn,
            cfg,
        )

        # --------------------------------------------------
        # 2. SHAP
        # --------------------------------------------------
        shap_result = shap_exp(
            [text],
            max_evals=args.shap_evals,
        )

        raw_shap_scores = get_shap_word_scores(
            shap_result,
            predicted_class,
        )

        shap_scores = convert_to_word_scores(
            words,
            raw_shap_scores,
        )

        shap_metrics = evaluate_one_explanation(
            words,
            shap_scores,
            predicted_class,
            predict_fn,
            cfg,
        )

        # --------------------------------------------------
        # 3. LLM self-explanation
        # --------------------------------------------------
        self_exp = wrapper.explain_self(text, top_k=5)

        self_label = get_llm_label_class(
            self_exp.get("label") if isinstance(self_exp, dict) else None
        )

        self_valid = bool(
            isinstance(self_exp, dict)
            and self_exp.get("valid", False)
        )

        self_label_agreement = (
            self_label == predicted_class
            if self_label is not None
            else False
        )

        self_scores = extract_self_scores(self_exp)

        if self_valid and self_label_agreement:
            self_metrics = evaluate_one_explanation(
                words,
                self_scores,
                predicted_class,
                predict_fn,
                cfg,
            )
        else:
            self_metrics = {
                "aopc_comprehensiveness": float("nan"),
                "aopc_sufficiency": float("nan"),
                "matched_word_count": 0.0,
                "evaluated_k_count": 0.0,
            }

        faithfulness_rows.append({
            "model": args.model_key,
            "sample_idx": sample_idx,
            "true_label": true_label,
            "predicted_label": predicted_class,
            "correct_prediction": predicted_class == true_label,

            "lime_aopc_comprehensiveness":
                lime_metrics["aopc_comprehensiveness"],
            "lime_aopc_sufficiency":
                lime_metrics["aopc_sufficiency"],
            "lime_matched_words":
                lime_metrics["matched_word_count"],

            "shap_aopc_comprehensiveness":
                shap_metrics["aopc_comprehensiveness"],
            "shap_aopc_sufficiency":
                shap_metrics["aopc_sufficiency"],
            "shap_matched_words":
                shap_metrics["matched_word_count"],

            "self_explanation_valid": self_valid,
            "self_label": self_label,
            "self_label_agreement": self_label_agreement,
            "self_aopc_comprehensiveness":
                self_metrics["aopc_comprehensiveness"],
            "self_aopc_sufficiency":
                self_metrics["aopc_sufficiency"],
            "self_matched_words":
                self_metrics["matched_word_count"],
        })

        # --------------------------------------------------
        # 4. RQ4 stability on configured subset only
        # --------------------------------------------------
        if int(eval_df.iloc[sample_idx]["idx"]) in stability_original_indices:
            original_lime_top = ranked_words(lime_scores)
            original_shap_top = ranked_words(shap_scores)
            original_self_top = ranked_words(self_scores)

            for perturbation_name, perturbation_fn in [
                ("filler", perturb_filler),
                ("punct_norm", perturb_punct_norm),
            ]:
                perturbed_text = perturbation_fn(text)
                perturbed_words = perturbed_text.split()

                # LIME stability
                perturbed_lime_result = lime_exp.explain_instance(
                    perturbed_text,
                    predict_fn,
                    labels=(predicted_class,),
                    num_features=max(1, len(perturbed_words)),
                    num_samples=args.lime_samples,
                )

                perturbed_lime_items = perturbed_lime_result.as_list(
                    label=predicted_class
                )
                perturbed_lime_scores = convert_to_word_scores(
                    perturbed_words,
                    perturbed_lime_items,
                )

                # SHAP stability
                perturbed_shap_result = shap_exp(
                    [perturbed_text],
                    max_evals=args.shap_evals,
                )

                perturbed_raw_shap = get_shap_word_scores(
                    perturbed_shap_result,
                    predicted_class,
                )

                perturbed_shap_scores = convert_to_word_scores(
                    perturbed_words,
                    perturbed_raw_shap,
                )

                # LLM stability
                perturbed_self_exp = wrapper.explain_self(
                    perturbed_text,
                    top_k=5,
                )

                perturbed_self_valid = bool(
                    isinstance(perturbed_self_exp, dict)
                    and perturbed_self_exp.get("valid", False)
                )

                perturbed_self_label = get_llm_label_class(
                    perturbed_self_exp.get("label")
                    if isinstance(perturbed_self_exp, dict)
                    else None
                )

                perturbed_self_agreement = (
                    perturbed_self_label == predicted_class
                )

                perturbed_self_scores = (
                    extract_self_scores(perturbed_self_exp)
                    if perturbed_self_valid and perturbed_self_agreement
                    else {}
                )

                stability_rows.append({
                    "model": args.model_key,
                    "sample_idx": sample_idx,
                    "perturbation": perturbation_name,

                    "lime_jaccard": safe_jaccard(
                        original_lime_top,
                        ranked_words(perturbed_lime_scores),
                    ),
                    "shap_jaccard": safe_jaccard(
                        original_shap_top,
                        ranked_words(perturbed_shap_scores),
                    ),
                    "self_jaccard": (
                        safe_jaccard(
                            original_self_top,
                            ranked_words(perturbed_self_scores),
                        )
                        if self_valid
                        and self_label_agreement
                        and perturbed_self_valid
                        and perturbed_self_agreement
                        else float("nan")
                    ),

                    "self_original_valid": self_valid,
                    "self_perturbed_valid": perturbed_self_valid,
                    "self_original_label_agreement": self_label_agreement,
                    "self_perturbed_label_agreement":
                        perturbed_self_agreement,
                })

        # Save only after this sample and its stability tests finish.
        save_benchmark_checkpoint(
            checkpoint_path,
            run_metadata,
            faithfulness_rows,
            stability_rows,
        )

        completed_sample_indices.add(sample_idx)

    # ------------------------------------------------------
    # Save separate result files
    # ------------------------------------------------------
    faithfulness_df = pd.DataFrame(faithfulness_rows)
    stability_df = pd.DataFrame(stability_rows)

    accuracy = correct / len(texts)

    faithfulness_df["model_accuracy"] = accuracy

    faithfulness_path = (
        out_dir / f"faithfulness_results_{args.model_key}.csv"
    )
    stability_path = (
        out_dir / f"stability_results_{args.model_key}.csv"
    )

    faithfulness_df.to_csv(faithfulness_path, index=False)
    stability_df.to_csv(stability_path, index=False)

    print("\n========== BENCHMARK COMPLETE ==========")
    print(f"Model: {args.model_key}")
    print(f"Accuracy: {correct}/{len(texts)} = {accuracy:.4f}")
    print(f"Faithfulness results: {faithfulness_path}")
    print(f"Stability results: {stability_path}")
    print("========================================")


if __name__ == "__main__":
    main()
