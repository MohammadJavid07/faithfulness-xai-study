import pandas as pd
from pathlib import Path
from typing import Any
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.utils.io import ensure_dir, load_pickle, save_pickle
from src.utils.text import tokenize_words


class LinearLogRegClassifier:
    """TF-IDF + L2 Logistic Regression with exact log-odds feature attributions."""

    def __init__(
        self,
        max_features: int = 10000,
        c_value: float = 1.0,
        max_iter: int = 1000,
        seed: int = 42,
    ) -> None:
        self.max_features = max_features
        self.c_value = c_value
        self.max_iter = max_iter
        self.seed = seed

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            max_features=max_features,
            token_pattern=r"(?u)\b\w+\b",
        )
        self.model = LogisticRegression(
            C=c_value,
            penalty="l2",
            max_iter=max_iter,
            random_state=seed,
        )
        self._vocab_to_idx: dict[str, int] = {}

    def fit(self, texts: list[str], labels: list[int] | np.ndarray) -> "LinearLogRegClassifier":
        X = self.vectorizer.fit_transform(texts)
        self.model.fit(X, np.asarray(labels))
        self._vocab_to_idx = {
            term: idx for term, idx in self.vectorizer.vocabulary_.items()
        }
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Return class probabilities of shape (N, 2) for [negative, positive]."""
        X = self.vectorizer.transform(texts)
        return self.model.predict_proba(X)

    def predict(self, texts: list[str]) -> np.ndarray:
        X = self.vectorizer.transform(texts)
        return self.model.predict(X)

    def exact_word_contributions(
        self,
        text: str,
        target_class: int | None = None,
    ) -> dict[str, float]:
        """
        Compute exact log-odds contribution beta_w * tfidf(w, x) per word in `text`.
        Positive values push toward class 1 (positive sentiment) for binary coef_[0].
        """
        if target_class is None:
            target_class = int(self.predict([text])[0])

        weights = self.model.coef_[0].astype(np.float64)
        if target_class == 0:
            weights = -weights

        tfidf_row = self.vectorizer.transform([text]).tocoo()
        tfidf_map: dict[int, float] = {
            int(col): float(val) for col, val in zip(tfidf_row.col, tfidf_row.data)
        }

        words = tokenize_words(text)
        word_contribs: dict[str, float] = {}
        for w in words:
            term = w.lower()
            col_idx = self._vocab_to_idx.get(term)
            if col_idx is not None and col_idx in tfidf_map:
                word_contribs[w] = float(weights[col_idx] * tfidf_map[col_idx])
            else:
                word_contribs[w] = 0.0
        return word_contribs

    def save(self, path: str | Path) -> None:
        target = Path(path)
        ensure_dir(target.parent)
        save_pickle(
            {
                "max_features": self.max_features,
                "c_value": self.c_value,
                "max_iter": self.max_iter,
                "seed": self.seed,
                "vectorizer": self.vectorizer,
                "model": self.model,
                "_vocab_to_idx": self._vocab_to_idx,
            },
            target,
        )

    @classmethod
    def load(cls, path: str | Path) -> "LinearLogRegClassifier":
        payload: dict[str, Any] = load_pickle(path)
        obj = cls(
            max_features=payload["max_features"],
            c_value=payload["c_value"],
            max_iter=payload["max_iter"],
            seed=payload["seed"],
        )
        obj.vectorizer = payload["vectorizer"]
        obj.model = payload["model"]
        obj._vocab_to_idx = payload["_vocab_to_idx"]
        return obj