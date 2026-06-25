from pathlib import Path

import config


def test_all_paths_are_path_objects():
    for attr in (
        "DATA_DIR",
        "TRAIN_CSV",
        "TRAIN_AUG_CSV",
        "VAL_CSV",
        "TEST_CSV",
        "ARTIFACTS_DIR",
        "WEIGHTS_DIR",
        "MODEL_DIR",
        "TRAIN_INDEX",
        "REPORTS_DIR",
        "TENSORBOARD_DIR",
    ):
        assert isinstance(getattr(config, attr), Path), attr


def test_directory_relationships():
    assert config.MODEL_DIR == config.WEIGHTS_DIR
    assert config.TRAIN_INDEX.parent == config.WEIGHTS_DIR
    assert config.TRAIN_CSV.parent == config.DATA_DIR
    assert config.VAL_CSV.parent == config.DATA_DIR
    assert config.TEST_CSV.parent == config.DATA_DIR


def test_column_names():
    assert config.TEXT_COL == "text"
    assert config.LABEL_COL == "category"


def test_default_model():
    assert config.DEFAULT_MODEL == "albert-base-v2"
