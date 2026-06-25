from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

import pytest
from helpers import INTENTS
from predict import Prediction, SimilarExample


def _mock_clf() -> MagicMock:
    clf = MagicMock()
    clf.id2label = {i: INTENTS[i] for i in range(len(INTENTS))}
    clf.predict.return_value = Prediction(
        intent=INTENTS[0],
        confidence=0.99,
        top_intents=[{"intent": INTENTS[0], "confidence": 0.99}],
        similar_examples=[SimilarExample(text="eg", intent=INTENTS[0], score=0.95)],
    )
    return clf


@pytest.fixture(scope="module")
def client():
    mock = _mock_clf()
    sys.modules.pop("serve", None)
    with patch("predict.Classifier", return_value=mock):
        import serve
        from fastapi.testclient import TestClient

        yield TestClient(serve.app), mock
    sys.modules.pop("serve", None)


def test_health_ok(client):
    c, _ = client
    resp = c.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["intents"] == len(INTENTS)


def test_predict_valid(client):
    c, mock = client
    resp = c.post("/predict", json={"text": "my card is not working"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["intent"] == INTENTS[0]
    assert body["confidence"] == 0.99
    mock.predict.assert_called_with("my card is not working")


def test_predict_empty_string_rejected(client):
    c, _ = client
    resp = c.post("/predict", json={"text": ""})
    assert resp.status_code == 422
