#!/usr/bin/env bash
# End-to-end reproduction of the TakeMeter pipeline (local equivalent of the
# Colab notebook). Run from the repo root.
set -e
cd "$(dirname "$0")/.."

echo "==> 1/4  Building dataset CSV"
python3 scripts/build_dataset.py

echo "==> 2/4  Fine-tuning DistilBERT (Sections 2-4)"
TOKENIZERS_PARALLELISM=false python3 -m src.finetune

echo "==> 3/4  Zero-shot Groq baseline (Section 5) — needs GROQ_API_KEY / .env"
if [ -n "$GROQ_API_KEY" ] || [ -f .env ]; then
  python3 -m src.baseline
else
  echo "    (skipped — no GROQ_API_KEY set and no .env file)"
fi

echo "==> 4/4  Comparison + export (Section 6)"
python3 -m src.compare

echo "Done. See evaluation_results.json, confusion_matrix.png, outputs/report_tables.md"
