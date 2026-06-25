"""Paths and constants used across the model code."""

from pathlib import Path

_HERE = Path(__file__).resolve().parent
REPO_ROOT = _HERE.parent

DATA_DIR = REPO_ROOT / "data" / "processed"
TRAIN_CSV = DATA_DIR / "train.csv"
TRAIN_AUG_CSV = DATA_DIR / "train_augmented.csv"
VAL_CSV = DATA_DIR / "val.csv"
TEST_CSV = DATA_DIR / "test.csv"

# Transient training outputs — gitignored
ARTIFACTS_DIR = _HERE / "artifacts"
REPORTS_DIR = ARTIFACTS_DIR / "reports"
TENSORBOARD_DIR = ARTIFACTS_DIR / "tensorboard"

# Committed to GitHub: model weights + embedding index
WEIGHTS_DIR = _HERE / "weights"
MODEL_DIR = WEIGHTS_DIR
TRAIN_INDEX = WEIGHTS_DIR / "train_index.npz"

TEXT_COL = "text"
LABEL_COL = "category"

DEFAULT_MODEL = "albert-base-v2"
