from __future__ import annotations

import csv
import json
import random
import urllib.request
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
RAW_DIR = HERE / "data" / "raw"
PROCESSED_DIR = HERE / "data" / "processed"

RAW_TRAIN = RAW_DIR / "train.csv"
RAW_TEST = RAW_DIR / "test.csv"
NEW_EXAMPLES = HERE / "data" / "new_examples.json"

_BASE = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data"
DOWNLOAD_URLS = {
    RAW_TRAIN: f"{_BASE}/train.csv",
    RAW_TEST: f"{_BASE}/test.csv",
}

TEXT_COL = "text"
LABEL_COL = "category"
TRAIN_VAL_RATIO = 0.8
SEED = 42


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {url}")
    with urllib.request.urlopen(url, timeout=30) as resp:  # noqa: S310
        dest.write_bytes(resp.read())
    print(f"  saved -> {dest}")


def _read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or TEXT_COL not in rows[0] or LABEL_COL not in rows[0]:
        msg = (
            f"{path} must have '{TEXT_COL}' and '{LABEL_COL}' columns; "
            f"found {list(rows[0].keys()) if rows else '(empty)'}"
        )
        raise ValueError(msg)
    return rows


def _write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[TEXT_COL, LABEL_COL])
        writer.writeheader()
        writer.writerows(rows)


def _dedup(rows: list[dict]) -> list[dict]:
    seen: set[str] = set()
    out = []
    for r in rows:
        key = r[TEXT_COL].strip()
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def _stratified_split(
    rows: list[dict],
    train_ratio: float,
    seed: int,
) -> tuple[list[dict], list[dict]]:
    """
    Split rows into train/val, keeping the label balance the same.

    Goes label by label so every intent ends up in both splits
    (at least 1 example stays in train).
    """
    rng = random.Random(seed)
    by_label: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_label[r[LABEL_COL]].append(r)

    train, val = [], []
    for label_rows in by_label.values():
        shuffled = label_rows[:]
        rng.shuffle(shuffled)
        cut = max(1, round(len(shuffled) * train_ratio))
        train.extend(shuffled[:cut])
        val.extend(shuffled[cut:])

    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def main() -> None:
    missing = [p for p in (RAW_TRAIN, RAW_TEST) if not p.exists()]
    if missing:
        print("Raw data not found — downloading from PolyAI/task-specific-datasets …")
        for path in missing:
            _download(DOWNLOAD_URLS[path], path)
    else:
        print(f"Raw data already present in {RAW_DIR}")

    raw_train = _dedup(_read_csv(RAW_TRAIN))
    raw_test = _dedup(_read_csv(RAW_TEST))
    print(
        f"After dedup: {len(raw_train)} train rows, {len(raw_test)} test rows "
        f"across {len({r[LABEL_COL] for r in raw_train})} intents."
    )

    train_rows, val_rows = _stratified_split(raw_train, TRAIN_VAL_RATIO, SEED)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    _write_csv(train_rows, PROCESSED_DIR / "train.csv")
    _write_csv(val_rows, PROCESSED_DIR / "val.csv")
    _write_csv(raw_test, PROCESSED_DIR / "test.csv")
    print(f"Wrote processed splits -> train={len(train_rows)}, val={len(val_rows)}, test={len(raw_test)}")

    if NEW_EXAMPLES.exists():
        extra = json.loads(NEW_EXAMPLES.read_text(encoding="utf-8"))
        combined = _dedup(train_rows + extra)
        added = len(combined) - len(train_rows)
        _write_csv(combined, PROCESSED_DIR / "train_augmented.csv")
        print(f"Wrote train_augmented.csv (+{added} unique new examples).")
    else:
        print(f"No {NEW_EXAMPLES.name} found — skipping augmented split.")


if __name__ == "__main__":
    main()
