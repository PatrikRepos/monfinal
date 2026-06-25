from __future__ import annotations

from unittest.mock import patch

import config
import numpy as np
import pytest
from helpers import HIDDEN_SIZE, INTENTS, NUM_LABELS
from predict import Classifier, Prediction, SimilarExample


def _make_clf(
    tmp_path,
    fake_tokenizer,
    fake_model,
    *,
    prebuilt_index: bool = True,
    sample_df=None,
) -> Classifier:
    if prebuilt_index:
        emb = np.eye(NUM_LABELS, HIDDEN_SIZE, dtype=np.float32)
        index_path = tmp_path / "train_index.npz"
        np.savez_compressed(
            index_path,
            emb=emb,
            texts=np.array([f"example {i}" for i in range(NUM_LABELS)], dtype=object),
            labels=np.array(INTENTS, dtype=object),
        )
    else:
        index_path = tmp_path / "missing_index.npz"

    with (
        patch("predict.AutoTokenizer.from_pretrained", return_value=fake_tokenizer),
        patch(
            "predict.AutoModelForSequenceClassification.from_pretrained",
            return_value=fake_model,
        ),
        patch.object(config, "TRAIN_INDEX", index_path),
    ):
        if not prebuilt_index:
            with patch("predict.load_split", return_value=sample_df):
                clf = Classifier(model_dir=str(tmp_path))
        else:
            clf = Classifier(model_dir=str(tmp_path))

    return clf


def test_init_loads_cached_index(tmp_path, fake_tokenizer, fake_model):
    clf = _make_clf(tmp_path, fake_tokenizer, fake_model)
    assert clf._index_emb.shape == (NUM_LABELS, HIDDEN_SIZE)
    assert clf._index_texts == [f"example {i}" for i in range(NUM_LABELS)]
    assert clf._index_labels == INTENTS
    assert len(clf.id2label) == NUM_LABELS


def test_init_builds_index_when_missing(tmp_path, fake_tokenizer, fake_model, sample_df):
    index_path = tmp_path / "missing_index.npz"
    clf = _make_clf(
        tmp_path,
        fake_tokenizer,
        fake_model,
        prebuilt_index=False,
        sample_df=sample_df,
    )
    assert index_path.exists(), "index file should have been saved"
    assert clf._index_emb is not None
    assert len(clf._index_texts) == len(sample_df)


def test_predict_returns_prediction(tmp_path, fake_tokenizer, fake_model):
    clf = _make_clf(tmp_path, fake_tokenizer, fake_model)
    pred = clf.predict("my card is not working")
    assert isinstance(pred, Prediction)
    assert pred.intent in INTENTS
    assert 0.0 <= pred.confidence <= 1.0
    assert 1 <= len(pred.top_intents) <= 3
    assert 1 <= len(pred.similar_examples) <= 5


def test_predict_empty_string_raises(tmp_path, fake_tokenizer, fake_model):
    clf = _make_clf(tmp_path, fake_tokenizer, fake_model)
    with pytest.raises(ValueError, match="non-empty"):
        clf.predict("")


def test_predict_whitespace_only_raises(tmp_path, fake_tokenizer, fake_model):
    clf = _make_clf(tmp_path, fake_tokenizer, fake_model)
    with pytest.raises(ValueError, match="non-empty"):
        clf.predict("   ")


def test_prediction_to_dict():
    pred = Prediction(
        intent="card_issue",
        confidence=0.9,
        top_intents=[{"intent": "card_issue", "confidence": 0.9}],
        similar_examples=[SimilarExample(text="eg", intent="card_issue", score=0.8)],
    )
    d = pred.to_dict()
    assert d["intent"] == "card_issue"
    assert d["confidence"] == 0.9
    assert d["similar_examples"][0]["score"] == 0.8


def test_similar_example_fields():
    ex = SimilarExample(text="hello", intent="greet", score=0.95)
    assert ex.text == "hello"
    assert ex.intent == "greet"
    assert ex.score == 0.95
