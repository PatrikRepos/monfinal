"""Simple baseline using tfidf + logistic regression, just to compare with the real model."""

from __future__ import annotations

import json

import config
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

from data import load_all


def main() -> None:
    train_df, val_df, test_df = load_all()

    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=2000, C=10.0, n_jobs=-1)),
        ]
    )

    pipe.fit(train_df[config.TEXT_COL], train_df[config.LABEL_COL])

    def score(df, name):
        preds = pipe.predict(df[config.TEXT_COL])
        y = df[config.LABEL_COL]
        m = {
            "accuracy": accuracy_score(y, preds),
            "f1_macro": f1_score(y, preds, average="macro"),
            "f1_weighted": f1_score(y, preds, average="weighted"),
        }
        print(f"{name}: " + json.dumps(m))
        return m

    results = {"validation": score(val_df, "val"), "test": score(test_df, "test")}

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.REPORTS_DIR / "baseline_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {config.REPORTS_DIR / 'baseline_metrics.json'}")


if __name__ == "__main__":
    main()
