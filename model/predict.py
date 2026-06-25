from __future__ import annotations

import sys
from dataclasses import asdict, dataclass

import config
import numpy as np
import torch
from torch.nn import functional
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data import load_split


@dataclass
class SimilarExample:
    text: str
    intent: str
    score: float


@dataclass
class Prediction:
    intent: str
    confidence: float
    top_intents: list[dict]
    similar_examples: list[SimilarExample]

    def to_dict(self) -> dict:
        return asdict(self)


class Classifier:
    """
    Loads the fine-tuned model and runs predictions.

    Also keeps an embedding index of the training examples so we can
    show the most similar examples for a given query.
    """

    def __init__(self, model_dir=None, device: str | None = None):
        model_dir = str(model_dir or config.MODEL_DIR)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device).eval()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}

        self._index_texts: list[str] = []
        self._index_labels: list[str] = []
        self._index_emb: np.ndarray | None = None
        self._load_or_build_index()

    @torch.no_grad()
    def _embed(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """
        Get sentence embeddings by mean-pooling the last hidden layer.

        Done in batches so we don't run out of GPU memory.
        """
        out = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = self.tokenizer(batch, truncation=True, max_length=64, padding=True, return_tensors="pt").to(
                self.device
            )
            hidden = self.model(**enc, output_hidden_states=True).hidden_states[-1]
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            pooled = functional.normalize(pooled, p=2, dim=1)
            out.append(pooled.cpu().numpy())
        return np.vstack(out).astype(np.float32)

    def _load_or_build_index(self) -> None:
        """Load the saved embedding index, or build it the first time and save it."""
        if config.TRAIN_INDEX.exists():
            data = np.load(config.TRAIN_INDEX, allow_pickle=True)
            self._index_emb = data["emb"]
            self._index_texts = data["texts"].tolist()
            self._index_labels = data["labels"].tolist()
            return
        train_df = load_split(config.TRAIN_CSV)
        self._index_texts = train_df[config.TEXT_COL].tolist()
        self._index_labels = train_df[config.LABEL_COL].tolist()
        self._index_emb = self._embed(self._index_texts)
        config.TRAIN_INDEX.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            config.TRAIN_INDEX,
            emb=self._index_emb,
            texts=np.array(self._index_texts, dtype=object),
            labels=np.array(self._index_labels, dtype=object),
        )

    @torch.no_grad()
    def predict(self, text: str, top_k: int = 3, n_similar: int = 5) -> Prediction:
        """
        Predict the intent for a single text.

        Args:
            text: the user's banking query.
            top_k: how many top intents to return.
            n_similar: how many similar examples to return.

        Returns:
            A Prediction with the best intent, top intents and similar examples.

        """
        if not text or not text.strip():
            msg = "text must be a non-empty string"
            raise ValueError(msg)

        enc = self.tokenizer(text, truncation=True, max_length=64, return_tensors="pt").to(self.device)
        logits = self.model(**enc).logits.squeeze(0)
        probs = functional.softmax(logits, dim=-1).cpu().numpy()

        order = probs.argsort()[::-1]
        top = [{"intent": self.id2label[int(i)], "confidence": float(probs[i])} for i in order[:top_k]]

        q = self._embed([text])[0]
        sims = self._index_emb @ q
        best = sims.argsort()[::-1][:n_similar]
        similar = [
            SimilarExample(
                text=self._index_texts[j],
                intent=self._index_labels[j],
                score=float(sims[j]),
            )
            for j in best
        ]

        return Prediction(
            intent=top[0]["intent"],
            confidence=top[0]["confidence"],
            top_intents=top,
            similar_examples=similar,
        )


if __name__ == "__main__":
    text = " ".join(sys.argv[1:]) or "I made a transfer but the recipient hasn't received it"
    clf = Classifier()
    pred = clf.predict(text)
    import json

    print(json.dumps(pred.to_dict(), indent=2))
