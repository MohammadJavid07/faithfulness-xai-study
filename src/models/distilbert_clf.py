from pathlib import Path
from typing import Any
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.utils.io import ensure_dir


class _TextLabelDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int] | None = None) -> None:
        self.texts = list(texts)
        self.labels = list(labels) if labels is not None else None

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = {"text": self.texts[idx]}
        if self.labels is not None:
            item["label"] = int(self.labels[idx])
        return item


class DistilBERTClassifier:
    """Fine-tuned DistilBERT sequence classifier for SST-2 sentiment."""

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        max_length: int = 128,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.max_length = int(max_length)
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=2,
        ).to(self.device)

    def _collate_batch(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        texts = [b["text"] for b in batch]
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        if "label" in batch[0]:
            encoded["labels"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        return encoded

    def fit(
        self,
        train_texts: list[str],
        train_labels: list[int] | np.ndarray,
        val_texts: list[str] | None = None,
        val_labels: list[int] | np.ndarray | None = None,
        epochs: int = 2,
        batch_size: int = 32,
        lr: float = 2e-5,
    ) -> "DistilBERTClassifier":
        train_ds = _TextLabelDataset(train_texts, list(train_labels))
        train_loader = DataLoader(
            train_ds,
            batch_size=int(batch_size),
            shuffle=True,
            collate_fn=self._collate_batch,
        )

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=float(lr))

        for _ in range(int(epochs)):
            self.model.train()
            for batch in train_loader:
                optimizer.zero_grad()
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                outputs.loss.backward()
                optimizer.step()

            if val_texts is not None and val_labels is not None:
                _ = self.evaluate_accuracy(val_texts, val_labels, batch_size=batch_size)

        return self

    @torch.no_grad()
    def predict_proba(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """Return class probabilities of shape (N, 2) for [negative, positive]."""
        if not texts:
            return np.zeros((0, 2), dtype=np.float64)

        self.model.eval()
        ds = _TextLabelDataset(list(texts))
        loader = DataLoader(
            ds,
            batch_size=int(batch_size),
            shuffle=False,
            collate_fn=self._collate_batch,
        )

        probs_list: list[np.ndarray] = []
        for batch in loader:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to_device(self.device) if hasattr(attention_mask, "to_device") else batch["attention_mask"].to(self.device)
            logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            probs_list.append(probs)

        return np.vstack(probs_list).astype(np.float64)

    def predict(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        probs = self.predict_proba(texts, batch_size=batch_size)
        return np.argmax(probs, axis=-1)

    def evaluate_accuracy(
        self,
        texts: list[str],
        labels: list[int] | np.ndarray,
        batch_size: int = 64,
    ) -> float:
        preds = self.predict(texts, batch_size=batch_size)
        y = np.asarray(labels)
        return float(np.mean(preds == y))

    def save(self, checkpoint_dir: str | Path) -> None:
        target = ensure_dir(checkpoint_dir)
        self.model.save_pretrained(target)
        self.tokenizer.save_pretrained(target)

    @classmethod
    def load(
        cls,
        checkpoint_dir: str | Path,
        max_length: int = 128,
        device: str | None = None,
    ) -> "DistilBERTClassifier":
        obj = cls(model_name=str(checkpoint_dir), max_length=max_length, device=device)
        return obj