from __future__ import annotations

import config
import pandas as pd


def load_split(path) -> pd.DataFrame:
    """Load one CSV split and check it has the columns we need."""
    df = pd.read_csv(path)
    if config.TEXT_COL not in df or config.LABEL_COL not in df:
        msg = (
            f"{path} must contain '{config.TEXT_COL}' and '{config.LABEL_COL}' columns; "
            f"found {list(df.columns)}. Run scripts/data_prep.py first."
        )
        raise ValueError(msg)
    return df


def build_label_maps(train_df: pd.DataFrame) -> tuple[dict[str, int], dict[int, str]]:
    """Make the label->id and id->label dicts from the training data."""
    labels = sorted(train_df[config.LABEL_COL].unique())
    label2id = {label: i for i, label in enumerate(labels)}
    id2label = {i: label for label, i in label2id.items()}
    return label2id, id2label


def load_all(train_csv=None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, val and test splits. Pass train_csv to override the default train path."""
    return (
        load_split(train_csv or config.TRAIN_CSV),
        load_split(config.VAL_CSV),
        load_split(config.TEST_CSV),
    )
