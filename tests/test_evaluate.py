from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import config
import pandas as pd
from evaluate import main, predict_batch
from helpers import INTENTS, NUM_LABELS


def _make_mock_clf(fake_tokenizer, fake_model) -> MagicMock:
    clf = MagicMock()
    clf.device = "cpu"
    clf.tokenizer = fake_tokenizer
    clf.model = fake_model
    clf.id2label = {i: INTENTS[i] for i in range(NUM_LABELS)}
    return clf


def test_predict_batch_lengths(fake_tokenizer, fake_model):
    clf = _make_mock_clf(fake_tokenizer, fake_model)
    texts = ["card broken", "transfer failed", "verify me"]
    preds, confs = predict_batch(clf, texts)
    assert len(preds) == 3
    assert len(confs) == 3


def test_predict_batch_outputs_valid_types(fake_tokenizer, fake_model):
    clf = _make_mock_clf(fake_tokenizer, fake_model)
    preds, confs = predict_batch(clf, ["some text"])
    assert preds[0] in INTENTS
    assert 0.0 <= confs[0] <= 1.0


def test_main_writes_all_report_files(tmp_path, fake_tokenizer, fake_model):
    test_df = pd.DataFrame(
        {
            "text": ["card bad", "transfer bad", "identity bad", "card fine"],
            "category": [INTENTS[0], INTENTS[1], INTENTS[2], INTENTS[0]],
        }
    )
    mock_clf = _make_mock_clf(fake_tokenizer, fake_model)

    with (
        patch("evaluate.load_split", return_value=test_df),
        patch("evaluate.Classifier", return_value=mock_clf),
        patch.object(config, "REPORTS_DIR", tmp_path),
        patch.object(config, "TEST_CSV", tmp_path / "test.csv"),
    ):
        main()

    assert (tmp_path / "test_report.json").exists()
    assert (tmp_path / "errors.csv").exists()
    assert (tmp_path / "confused_pairs.csv").exists()

    report = json.loads((tmp_path / "test_report.json").read_text())
    assert "accuracy" in report["metrics"]
    assert report["metrics"]["n_test"] == len(test_df)
