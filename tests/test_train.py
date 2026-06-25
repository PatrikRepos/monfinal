from __future__ import annotations

import argparse
from unittest.mock import MagicMock, patch

import config
import numpy as np
from train import BankingDataset, compute_metrics, main, parse_args


def test_compute_metrics_perfect():
    logits = np.array([[2.0, 0.1, 0.1], [0.1, 2.0, 0.1], [0.1, 0.1, 2.0]])
    labels = np.array([0, 1, 2])
    m = compute_metrics((logits, labels))
    assert m["accuracy"] == 1.0
    assert m["f1_macro"] == 1.0
    assert m["f1_weighted"] == 1.0


def test_compute_metrics_imperfect():
    logits = np.array([[2.0, 0.1], [2.0, 0.1]])
    labels = np.array([0, 1])
    m = compute_metrics((logits, labels))
    assert m["accuracy"] == 0.5


def test_parse_args_defaults():
    with patch("sys.argv", ["train.py"]):
        args = parse_args()
    assert args.epochs == 10.0
    assert args.batch_size == 16
    assert args.fp16 is True
    assert args.model == config.DEFAULT_MODEL


def test_parse_args_overrides():
    with patch("sys.argv", ["train.py", "--epochs", "3", "--no-fp16", "--batch-size", "8"]):
        args = parse_args()
    assert args.epochs == 3.0
    assert args.fp16 is False
    assert args.batch_size == 8


def test_banking_dataset(sample_df, fake_tokenizer):
    from data import build_label_maps

    label2id, _ = build_label_maps(sample_df)
    ds = BankingDataset(sample_df, fake_tokenizer, label2id, max_length=64)
    assert len(ds) == len(sample_df)
    item = ds[0]
    assert set(item.keys()) == {"input_ids", "attention_mask", "labels"}
    assert isinstance(item["labels"], int)


def _mock_args(tmp_path, *, fp16: bool = False) -> argparse.Namespace:
    return argparse.Namespace(
        model="mock-model",
        epochs=1.0,
        batch_size=2,
        lr=5e-5,
        max_length=16,
        weight_decay=0.01,
        warmup_ratio=0.1,
        seed=42,
        fp16=fp16,
    )


def _mock_trainer():
    t = MagicMock()
    t.evaluate.side_effect = [
        {"eval_accuracy": 0.9, "eval_f1_macro": 0.9, "eval_f1_weighted": 0.9},
        {"test_accuracy": 0.9, "test_f1_macro": 0.9, "test_f1_weighted": 0.9},
    ]
    return t


def test_main_cpu(tmp_path, sample_df, fake_tokenizer, fake_model):
    mock_trainer = _mock_trainer()

    with (
        patch("train.parse_args", return_value=_mock_args(tmp_path)),
        patch("torch.cuda.is_available", return_value=False),
        patch("train.load_all", return_value=(sample_df, sample_df, sample_df)),
        patch("train.AutoTokenizer.from_pretrained", return_value=fake_tokenizer),
        patch("train.AutoModelForSequenceClassification.from_pretrained", return_value=fake_model),
        patch("train.TrainingArguments"),
        patch("train.DataCollatorWithPadding"),
        patch("train.Trainer", return_value=mock_trainer),
        patch.object(config, "ARTIFACTS_DIR", tmp_path),
        patch.object(config, "MODEL_DIR", tmp_path / "model"),
        patch.object(config, "REPORTS_DIR", tmp_path / "reports"),
        patch.object(config, "TENSORBOARD_DIR", tmp_path / "tensorboard"),
    ):
        main()

    mock_trainer.train.assert_called_once()
    mock_trainer.save_model.assert_called_once()
    assert (tmp_path / "reports" / "train_metrics.json").exists()


def test_main_gpu(tmp_path, sample_df, fake_tokenizer, fake_model):
    mock_trainer = _mock_trainer()

    with (
        patch("train.parse_args", return_value=_mock_args(tmp_path, fp16=True)),
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_name", return_value="Mock GPU"),
        patch("train.load_all", return_value=(sample_df, sample_df, sample_df)),
        patch("train.AutoTokenizer.from_pretrained", return_value=fake_tokenizer),
        patch("train.AutoModelForSequenceClassification.from_pretrained", return_value=fake_model),
        patch("train.TrainingArguments") as MockTA,
        patch("train.DataCollatorWithPadding"),
        patch("train.Trainer", return_value=mock_trainer),
        patch.object(config, "ARTIFACTS_DIR", tmp_path),
        patch.object(config, "MODEL_DIR", tmp_path / "model"),
        patch.object(config, "REPORTS_DIR", tmp_path / "reports"),
        patch.object(config, "TENSORBOARD_DIR", tmp_path / "tensorboard"),
    ):
        main()

    _, ta_kwargs = MockTA.call_args
    assert ta_kwargs.get("fp16") is True
    mock_trainer.train.assert_called_once()
