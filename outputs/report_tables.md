# Auto-generated report tables

## Overall accuracy

| Model | Accuracy |
|---|---|
| Zero-shot baseline (Groq llama-3.3-70b-versatile) | 0.977 |
| Fine-tuned DistilBERT | 0.814 |

## Fine-tuned — per-class metrics

| Label | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| analysis | 0.65 | 1.00 | 0.79 | 15 |
| hot_take | 1.00 | 0.43 | 0.60 | 14 |
| reaction | 1.00 | 1.00 | 1.00 | 14 |

## Baseline — per-class metrics

| Label | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| analysis | 1.00 | 0.93 | 0.97 | 15 |
| hot_take | 0.93 | 1.00 | 0.97 | 14 |
| reaction | 1.00 | 1.00 | 1.00 | 14 |

## Fine-tuned — confusion matrix (rows = true, cols = predicted)

| true \ pred | analysis | hot_take | reaction |
|---|---|---|---|
| **analysis** | 15 | 0 | 0 |
| **hot_take** | 8 | 6 | 0 |
| **reaction** | 0 | 0 | 14 |
