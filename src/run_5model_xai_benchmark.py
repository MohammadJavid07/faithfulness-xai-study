import argparse
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from datasets import load_dataset
from lime.lime_text import LimeTextExplainer
import shap

from src.models.hf_causal_llm import HFCausalSentimentLLM


def perturb_filler(text: str) -> str:
    return f"actually {text} really"


def perturb_punct_norm(text: str) -> str:
    return " ".join(text.replace(".", "").replace(",", "").replace("!", "").split()).lower()


def compute_aopc_comprehensiveness(predict_fn, text: str, ranked_tokens: List[str], max_k: int = 5) -> float:
    base_probs = predict_fn([text])[0]
    pred_cls = int(np.argmax(base_probs))
    base_conf = float(base_probs[pred_cls])
    words = text.split()
    if not words:
        return 0.0

    k_cap = min(max_k, len(words))
    drops = []
    removed = set()
    for tok in ranked_tokens[:k_cap]:
        removed.add(tok.lower())
        masked = " ".join("[UNK]" if w.lower() in removed else w for w in words)
        new_conf = float(predict_fn([masked])[0][pred_cls])
        drops.append(base_conf - new_conf)
    return float(np.mean(drops)) if drops else 0.0


def jaccard_top_k(a: List[str], b: List[str], k: int = 5) -> float:
    sa, sb = set(x.lower() for x in a[:k]), set(x.lower() for x in b[:k])
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(1, len(sa | sb))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-key", required=True, choices=["Qwen2.5-3B", "Llama-3.2-3B", "Mistral-7B"])
    parser.add_argument("--n-samples", type=int, default=10)
    parser.add_argument("--lime-samples", type=int, default=120)
    parser.add_argument("--shap-evals", type=int, default=120)
    parser.add_argument("--out-dir", default="/content/drive/MyDrive/faithfulness-xai-study/outputs/5model_bench")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset("glue", "sst2", split=f"validation[:{args.n_samples}]")
    texts = list(ds["sentence"])
    labels = list(ds["label"])

    wrapper = HFCausalSentimentLLM(args.model_key, load_in_4bit=True)
    predict_fn = lambda xs: np.array(wrapper.predict_proba(list(xs)), dtype=float)

    lime_exp = LimeTextExplainer(class_names=["negative", "positive"])
    masker = shap.maskers.Text(r"\W+")
    shap_exp = shap.Explainer(predict_fn, masker, output_names=["negative", "positive"])

    rows = []
    correct = 0

    for idx, (text, y_true) in enumerate(zip(texts, labels)):
        probs = predict_fn([text])[0]
        pred = int(np.argmax(probs))
        correct += int(pred == y_true)

        # 1. LIME
        lime_res = lime_exp.explain_instance(text, predict_fn, num_features=5, num_samples=args.lime_samples)
        lime_tokens = [w for w, _ in lime_res.as_list()]
        lime_aopc = compute_aopc_comprehensiveness(predict_fn, text, lime_tokens)

        # 2. SHAP
        shap_vals = shap_exp([text])
        vals = shap_vals.values[0][:, pred]
        toks = list(shap_vals.data[0])
        paired = sorted(zip(toks, vals), key=lambda kv: abs(float(kv[1])), reverse=True)
        shap_tokens = [t.strip() for t, _ in paired if t.strip()][:5]
        shap_aopc = compute_aopc_comprehensiveness(predict_fn, text, shap_tokens)

        # 3. LLM_SelfExp
        self_exp = wrapper.explain_self(text, top_k=5)
        self_tokens = [
            (item["token"] if isinstance(item, dict) else str(item))
            for item in self_exp.get("top_tokens", [])
        ][:5]
        self_aopc = compute_aopc_comprehensiveness(predict_fn, text, self_tokens)

        # 4. RQ4 stability (filler & punct_norm)
        for pert_name, pert_fn in [("filler", perturb_filler), ("punct_norm", perturb_punct_norm)]:
            p_text = pert_fn(text)
            p_lime = [w for w, _ in lime_exp.explain_instance(p_text, predict_fn, num_features=5, num_samples=args.lime_samples).as_list()]
            p_shap_vals = shap_exp([p_text])
            p_paired = sorted(
                zip(list(p_shap_vals.data[0]), p_shap_vals.values[0][:, pred]),
                key=lambda kv: abs(float(kv[1])),
                reverse=True,
            )
            p_shap = [t.strip() for t, _ in p_paired if t.strip()][:5]
            p_self = [
                (item["token"] if isinstance(item, dict) else str(item))
                for item in wrapper.explain_self(p_text, top_k=5).get("top_tokens", [])
            ][:5]

            rows.append({
                "model": args.model_key,
                "sample_idx": idx,
                "perturbation": pert_name,
                "lime_aopc": lime_aopc,
                "shap_aopc": shap_aopc,
                "self_aopc": self_aopc,
                "lime_jaccard": jaccard_top_k(lime_tokens, p_lime),
                "shap_jaccard": jaccard_top_k(shap_tokens, p_shap),
                "self_jaccard": jaccard_top_k(self_tokens, p_self),
            })

    df = pd.DataFrame(rows)
    df["accuracy"] = correct / max(1, len(texts))
    out_csv = out_dir / f"results_{args.model_key}.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved {out_csv} | accuracy={correct}/{len(texts)}")


if __name__ == "__main__":
    main()