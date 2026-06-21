"""Merge fine-tuned + baseline metrics into evaluation_results.json and emit
ready-to-paste markdown tables for the README.

Run AFTER finetune.py (required) and baseline.py (optional but expected).
If baseline metrics are missing, the comparison is marked 'pending key'.

Run:  python3 -m src.compare
"""
import json
import os

from . import config

FT_PATH = os.path.join(config.OUTPUT_DIR, "finetuned_metrics.json")
BL_PATH = os.path.join(config.OUTPUT_DIR, "baseline_metrics.json")
TABLES_MD = os.path.join(config.OUTPUT_DIR, "report_tables.md")


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def per_class_table(report):
    rows = ["| Label | Precision | Recall | F1 | Support |",
            "|---|---|---|---|---|"]
    for lab in config.LABEL_NAMES:
        m = report.get(lab, {})
        rows.append(
            f"| {lab} | {m.get('precision',0):.2f} | {m.get('recall',0):.2f} "
            f"| {m.get('f1-score',0):.2f} | {int(m.get('support',0))} |"
        )
    return "\n".join(rows)


def confusion_table(cm, labels):
    header = "| true \\ pred | " + " | ".join(labels) + " |"
    sep = "|---" * (len(labels) + 1) + "|"
    rows = [header, sep]
    for i, lab in enumerate(labels):
        rows.append(f"| **{lab}** | " + " | ".join(str(cm[i][j]) for j in range(len(labels))) + " |")
    return "\n".join(rows)


def main():
    ft = load(FT_PATH)
    if ft is None:
        raise SystemExit("Run `python3 -m src.finetune` first.")
    bl = load(BL_PATH)

    ft_acc = ft["accuracy"]
    results = {
        "model": config.MODEL_NAME,
        "baseline_model": config.GROQ_MODEL,
        "test_set_size": ft["test_size"],
        "label_map": config.LABEL_MAP,
        "finetuned_accuracy": round(ft_acc, 4),
        "finetuned_per_class_f1": {
            lab: round(ft["report"][lab]["f1-score"], 4) for lab in config.LABEL_NAMES
        },
    }
    if bl is not None:
        bl_acc = bl["accuracy"]
        results.update({
            "baseline_accuracy": round(bl_acc, 4),
            "baseline_per_class_f1": {
                lab: round(bl["report"][lab]["f1-score"], 4) for lab in config.LABEL_NAMES
            },
            "improvement": round(ft_acc - bl_acc, 4),
            "baseline_parseable": bl["parseable"],
        })
    else:
        results["baseline_accuracy"] = None
        results["baseline_status"] = "pending GROQ_API_KEY — run `python3 -m src.baseline`"

    with open(config.RESULTS_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {config.RESULTS_JSON}")

    # ── Markdown tables for README ─────────────────────────────────────────
    md = ["# Auto-generated report tables\n"]
    md.append("## Overall accuracy\n")
    md.append("| Model | Accuracy |")
    md.append("|---|---|")
    if bl is not None:
        md.append(f"| Zero-shot baseline (Groq {config.GROQ_MODEL}) | {bl['accuracy']:.3f} |")
    else:
        md.append(f"| Zero-shot baseline (Groq {config.GROQ_MODEL}) | _pending key_ |")
    md.append(f"| Fine-tuned DistilBERT | {ft_acc:.3f} |\n")

    md.append("## Fine-tuned — per-class metrics\n")
    md.append(per_class_table(ft["report"]) + "\n")
    if bl is not None:
        md.append("## Baseline — per-class metrics\n")
        md.append(per_class_table(bl["report"]) + "\n")

    md.append("## Fine-tuned — confusion matrix (rows = true, cols = predicted)\n")
    md.append(confusion_table(ft["confusion_matrix"], ft["labels"]) + "\n")

    with open(TABLES_MD, "w") as f:
        f.write("\n".join(md))
    print(f"Wrote {TABLES_MD}")
    print("\n".join(md))


if __name__ == "__main__":
    main()
