from unittest.mock import patch

import config
import pandas as pd
import pytest
from helpers import INTENTS

from data import build_label_maps, load_all, load_split


def test_load_split_ok(tmp_path, sample_df):
    csv = tmp_path / "split.csv"
    sample_df.to_csv(csv, index=False)
    result = load_split(csv)
    assert list(result["text"]) == list(sample_df["text"])
    assert list(result["category"]) == list(sample_df["category"])


def test_load_split_missing_columns_raises(tmp_path):
    bad = pd.DataFrame({"foo": [1], "bar": [2]})
    csv = tmp_path / "bad.csv"
    bad.to_csv(csv, index=False)
    with pytest.raises(ValueError, match="text"):
        load_split(csv)


def test_build_label_maps_sorted(sample_df):
    label2id, id2label = build_label_maps(sample_df)
    assert list(label2id.keys()) == sorted(INTENTS)
    for label, idx in label2id.items():
        assert id2label[idx] == label


def test_load_all_returns_three_splits(sample_df, tmp_path):
    for name in ("train.csv", "val.csv", "test.csv"):
        sample_df.to_csv(tmp_path / name, index=False)

    with (
        patch.object(config, "TRAIN_CSV", tmp_path / "train.csv"),
        patch.object(config, "VAL_CSV", tmp_path / "val.csv"),
        patch.object(config, "TEST_CSV", tmp_path / "test.csv"),
    ):
        train, val, test = load_all()

    assert len(train) == len(val) == len(test) == len(sample_df)


def test_load_all_uses_augmented_csv_when_provided(sample_df, tmp_path):
    aug_csv = tmp_path / "train_augmented.csv"
    sample_df.to_csv(aug_csv, index=False)
    sample_df.to_csv(tmp_path / "val.csv", index=False)
    sample_df.to_csv(tmp_path / "test.csv", index=False)

    with (
        patch.object(config, "VAL_CSV", tmp_path / "val.csv"),
        patch.object(config, "TEST_CSV", tmp_path / "test.csv"),
    ):
        train, val, test = load_all(aug_csv)

    assert len(train) == len(sample_df)
