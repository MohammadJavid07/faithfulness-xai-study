from typing import Any, Callable
import numpy as np
import shap

from src.utils.text import tokenize_words


class WordShapExplainer:
    """Word-level SHAP explainer returning `{word: shap_value}` for `target_class`."""

    def __init__(
        self,
        max_evals: int = 256,
        seed: int = 42,
    ) -> None:
        self.max_evals = int(max_evals)
        self.seed = int(seed)
        self._masker = shap.maskers.Text(tokenizer=r"\S+")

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

        def _wrapped_predict(texts: Any) -> np.ndarray:
            str_list = [str(t) for t in texts]
            return np.asarray(predict_proba_fn(str_list), dtype=np.float64)

        explainer = shap.Explainer(
            _wrapped_predict,
            masker=self._masker,
            seed=self.seed,
        )
        shap_values = explainer([joined_text], max_evals=self.max_evals)

        # Extract per-token values for target_class
        vals = np.asarray(shap_values.values[0], dtype=np.float64)
        if vals.ndim == 2:
            token_vals = vals[:, int(target_class)]
        else:
            token_vals = vals

        tokens = list(shap_values.data[0])
        n_align = min(len(words), len(tokens), len(token_vals))
        for i in range(n_align):
            scores[words[i]] = float(token_vals[i])

        return scores