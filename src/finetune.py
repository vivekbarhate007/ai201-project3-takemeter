"""Fine-tune distilbert-base-uncased on the TakeMeter dataset and evaluate.

Mirrors Sections 2-4 of the starter notebook, runnable locally (CPU or GPU).
Outputs:
  - outputs/takemeter-model/         saved model + tokenizer (used by the app)
  - confusion_matrix.png             committed artifact for the README
  - outputs/finetuned_test_predictions.csv   per-example preds + confidence
  - outputs/finetuned_metrics.json   accuracy + per-class report (for compare.py)

Run:  python3 -m src.finetune
"""
import json
import os

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay,
)
from datasets import Dataset
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, DataCollatorWithPadding,
    set_seed,
)

from . import config
from .data import load_splits


def make_dataset(df_split, tokenizer):
    ds = Dataset.from_pandas(
        df_split[["text", "label_id"]].rename(columns={"label_id": "labels"})
    )
    return ds.map(
        lambda ex: tokenizer(ex["text"], truncation=True, max_length=config.MAX_LENGTH),
        batched=True,
    )


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, preds)}


def main():
    set_seed(config.SEED)
    print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")

    train_df, val_df, test_df = load_splits()
    print(f"Train {len(train_df)} | Val {len(val_df)} | Test {len(test_df)}")

    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    train_ds = make_dataset(train_df, tokenizer)
    val_ds = make_dataset(val_df, tokenizer)
    test_ds = make_dataset(test_df, tokenizer)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        config.MODEL_NAME,
        num_labels=config.NUM_LABELS,
        id2label=config.ID_TO_LABEL,
        label2id=config.LABEL_MAP,
    )

    args = TrainingArguments(
        output_dir=config.MODEL_DIR,
        num_train_epochs=config.NUM_EPOCHS,
        per_device_train_batch_size=config.TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=config.EVAL_BATCH_SIZE,
        learning_rate=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
        warmup_steps=config.WARMUP_STEPS,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        logging_steps=10,
        seed=config.SEED,
        report_to="none",
    )

    trainer = Trainer(
        model=model, args=args,
        train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=collator, compute_metrics=compute_metrics,
    )

    print("Fine-tuning...")
    trainer.train()
    print("Done. Saving model.")
    trainer.save_model(config.MODEL_DIR)
    tokenizer.save_pretrained(config.MODEL_DIR)

    # ── Evaluate on locked test set ────────────────────────────────────────
    out = trainer.predict(test_ds)
    pred_ids = np.argmax(out.predictions, axis=-1)
    true_ids = out.label_ids
    probs = torch.nn.functional.softmax(torch.tensor(out.predictions), dim=-1).numpy()

    acc = accuracy_score(true_ids, pred_ids)
    report = classification_report(
        true_ids, pred_ids, target_names=config.LABEL_NAMES,
        zero_division=0, output_dict=True,
    )
    print(f"\nFine-tuned accuracy: {acc:.3f}\n")
    print(classification_report(true_ids, pred_ids,
                                target_names=config.LABEL_NAMES, zero_division=0))

    # Confusion matrix image
    cm = confusion_matrix(true_ids, pred_ids)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=config.LABEL_NAMES)
    fig, ax = plt.subplots(figsize=(7, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Fine-Tuned Model — Confusion Matrix (Test Set)")
    plt.tight_layout()
    plt.savefig(config.CONFUSION_PNG, dpi=150)
    print(f"Saved {config.CONFUSION_PNG}")

    # Per-example predictions (for error analysis + sample classifications)
    pred_df = test_df.copy()
    pred_df["true_label"] = [config.ID_TO_LABEL[i] for i in true_ids]
    pred_df["pred_label"] = [config.ID_TO_LABEL[i] for i in pred_ids]
    pred_df["confidence"] = [float(probs[i][pred_ids[i]]) for i in range(len(pred_ids))]
    pred_df["correct"] = pred_df["true_label"] == pred_df["pred_label"]
    pred_csv = os.path.join(config.OUTPUT_DIR, "finetuned_test_predictions.csv")
    pred_df[["text", "true_label", "pred_label", "confidence", "correct", "notes"]].to_csv(
        pred_csv, index=False
    )
    print(f"Saved {pred_csv}")

    with open(os.path.join(config.OUTPUT_DIR, "finetuned_metrics.json"), "w") as f:
        json.dump({
            "accuracy": acc,
            "report": report,
            "confusion_matrix": cm.tolist(),
            "labels": config.LABEL_NAMES,
            "test_size": int(len(test_df)),
        }, f, indent=2)
    print("Saved outputs/finetuned_metrics.json")


if __name__ == "__main__":
    main()
