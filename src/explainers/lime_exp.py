import re
from typing import Callable
import numpy as np
from lime.lime_text import LimeTextExplainer

from src.utils.text import normalize_word, tokenize_words


class WordLimeExplainer:
    """Word-level LIME explainer returning `{word: importance_score}` for `target_class`."""

    def __init__(
        self,
        class_names: tuple[str, str] = ("negative", "positive"),
        num_samples: int = 500,
        seed: int = 42,
    ) -> None:
        self.class_names = class_names
        self.num_samples = int(num_samples)
        self.seed = int(seed)
        self._explainer = LimeTextExplainer(
            class_names=list(class_names),
            split_expression=r"\S+",
            random_state=self.seed,
        )

    def explain_text(
        self,
        text: str,
        predict_proba_fn: Callable[[list[str]], np.ndarray],
        target_class: int | None = None,
    ) -> dict[str, float]:
        words = tokenize_words(text)
        scores: dict[str, float] = {w: 0.0 for w in words}
        if not words:
            return scores

        joined_text = " ".join(words)
        if target_class is None:
            init_probs = np.asarray(predict_proba_fn([joined_text]), dtype=np.float64)
            target_class = int(np.argmax(init_probs[0]))

        exp = self._explainer.explain_instance(
            joined_text,
            classifier_fn=lambda texts: np.asarray(predict_proba_fn(list(texts)), dtype=np.float64),
            num_features=len(words),
            num_samples=self.num_samples,
            labels=(int(target_class),),
        )

        raw_pairs = exp.as_list(label=int(target_class))
        norm_to_words: dict[str, list[str]] = {}
        for w in words:
            nw = normalize_word(w)
            if nw:
                norm_to_words.setdefault(nw, []).append(w)

        for token_str, weight in raw_pairs:
            clean_tok = re.sub(r"\s+", " ", str(token_str)).strip()
            if clean_tok in scores:
                scores[clean_tok] += float(weight)
                continue
            nw = normalize_word(clean_tok)
            matched = norm_to_words.get(nw, [])
            if matched:
                share = float(weight) / len(matched)
                for mw in matched:
                    scores[mw] += share

        return scores