"""Trains ALBERT-base on the banking data and saves the model to artifacts."""

from __future__ import annotations

import argparse
import json
from datetime import datetime

import config
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from data import build_label_maps, load_all


class BankingDataset(torch.utils.data.Dataset):
    """Wraps a dataframe as a torch Dataset for the Trainer."""

    def __init__(self, df, tokenizer, label2id, max_length):
        self.enc = tokenizer(df[config.TEXT_COL].tolist(), truncation=True, max_length=max_length)
        self.labels = [label2id[c] for c in df[config.LABEL_COL]]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {
            "input_ids": self.enc["input_ids"][i],
            "attention_mask": self.enc["attention_mask"][i],
            "labels": self.labels[i],
        }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune a transformer on BANKING77.")
    p.add_argument("--model", default=config.DEFAULT_MODEL, help="HF base model id.")
    p.add_argument("--epochs", type=float, default=10.0)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--max-length", type=int, default=64)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fp16", action="store_true", default=True)
    p.add_argument("--no-fp16", dest="fp16", action="store_false")
    return p.parse_args()


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
        "f1_weighted": f1_score(labels, preds, average="weighted"),
    }


def main() -> None:
    args = parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__}")
    else:
        print("WARNING: CUDA not available — training will run on CPU and be slow.")
    use_fp16 = args.fp16 and device == "cuda"

    run_name = f"{args.model.replace('/', '_')}_{datetime.now():%Y%m%d-%H%M%S}"
    tb_dir = config.TENSORBOARD_DIR / run_name

    train_df, val_df, test_df = load_all(config.TRAIN_AUG_CSV)
    label2id, id2label = build_label_maps(train_df)
    num_labels = len(label2id)
    print(f"Loaded {len(train_df)} train (augmented) / {len(val_df)} val / {len(test_df)} test across {num_labels} intents.")

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    train_ds = BankingDataset(train_df, tokenizer, label2id, args.max_length)
    val_ds = BankingDataset(val_df, tokenizer, label2id, args.max_length)
    test_ds = BankingDataset(test_df, tokenizer, label2id, args.max_length)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )

    training_args = TrainingArguments(
        output_dir=str(config.ARTIFACTS_DIR / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=64,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        fp16=use_fp16,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_steps=50,
        seed=args.seed,
        report_to="tensorboard",
        logging_dir=str(tb_dir),
        run_name=run_name,
        save_total_limit=1,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()

    print("\nFinal validation metrics:")
    val_metrics = trainer.evaluate(val_ds)
    print(json.dumps(val_metrics, indent=2))

    print("\nTest metrics:")
    test_metrics = trainer.evaluate(test_ds, metric_key_prefix="test")
    print(json.dumps(test_metrics, indent=2))

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(config.MODEL_DIR))
    tokenizer.save_pretrained(str(config.MODEL_DIR))

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.REPORTS_DIR / "train_metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {"args": vars(args), "validation": val_metrics, "test": test_metrics},
            f,
            indent=2,
        )
    # Build and save the embedding index alongside the weights so predict.py
    # starts instantly and the weights/ directory is fully self-contained.
    from predict import Classifier

    print("\nBuilding embedding index …")
    Classifier()
    print(f"Index saved to {config.TRAIN_INDEX}")

    print(f"\nSaved model to {config.MODEL_DIR}")
    print(f"Saved metrics to {config.REPORTS_DIR / 'train_metrics.json'}")
    print(f"TensorBoard logs: {tb_dir}")
    print(f"View with:  uv run tensorboard --logdir {config.TENSORBOARD_DIR}")


if __name__ == "__main__":
    main()
