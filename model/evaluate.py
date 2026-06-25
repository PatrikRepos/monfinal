"""Runs the trained model on the test set and saves the metrics + a list of the errors."""

from __future__ import annotations

import json
from collections import Counter

import config
import pandas as pd
import torch
from predict import Classifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.nn import functional

from data import load_split


@torch.no_grad()
def predict_batch(clf: Classifier, texts: list[str], batch_size: int = 64):
    """Predict intents and confidences for a list of texts, in batches."""
    all_pred, all_conf = [], []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = clf.tokenizer(batch, truncation=True, max_length=64, padding=True, return_tensors="pt").to(clf.device)
        probs = functional.softmax(clf.model(**enc).logits, dim=-1).cpu().numpy()
        idx = probs.argmax(axis=1)
        all_pred.extend(clf.id2label[int(i)] for i in idx)
        all_conf.extend(float(probs[r, i]) for r, i in enumerate(idx))
    return all_pred, all_conf


def main() -> None:

    test_df = load_split(config.TEST_CSV).reset_index(drop=True)
    clf = Classifier()

    texts = test_df[config.TEXT_COL].tolist()
    y_true = test_df[config.LABEL_COL].tolist()
    y_pred, conf = predict_batch(clf, texts)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "n_test": len(y_true),
    }
    print(json.dumps(metrics, indent=2))

    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.REPORTS_DIR / "test_report.json", "w", encoding="utf-8") as f:
        json.dump({"metrics": metrics, "per_class": report}, f, indent=2)

    res = pd.DataFrame(
        {
            "text": texts,
            "true": y_true,
            "pred": y_pred,
            "confidence": conf,
        }
    )
    errors = res[res["true"] != res["pred"]].sort_values("confidence", ascending=False)
    errors.to_csv(config.REPORTS_DIR / "errors.csv", index=False)

    confused = Counter((t, p) for t, p in zip(errors["true"], errors["pred"], strict=False))
    confused_df = pd.DataFrame([{"true": t, "pred": p, "count": c} for (t, p), c in confused.most_common(25)])
    confused_df.to_csv(config.REPORTS_DIR / "confused_pairs.csv", index=False)

    print(f"\n{len(errors)} errors out of {len(res)} ({len(errors) / len(res):.1%} error rate).")
    print("\nMost confused intent pairs (true -> pred):")
    print(confused_df.head(10).to_string(index=False))
    print("\nHighest-confidence mistakes (model was sure but wrong):")
    print(errors.head(5)[["text", "true", "pred", "confidence"]].to_string(index=False))
    print(f"\nReports written to {config.REPORTS_DIR}")


if __name__ == "__main__":
    main()
