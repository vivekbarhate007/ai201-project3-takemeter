"""Confidence calibration (stretch feature).

Reports whether the fine-tuned model's confidence is meaningful: mean confidence
on correct vs wrong test predictions, plus accuracy bucketed by confidence band.

Run:  python3 scripts/calibration.py
"""
import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRED = os.path.join(HERE, "outputs", "finetuned_test_predictions.csv")


def main():
    rows = list(csv.DictReader(open(PRED)))
    conf = np.array([float(r["confidence"]) for r in rows])
    correct = np.array([r["correct"] == "True" for r in rows])

    print(f"Test predictions: {len(rows)}  (correct {correct.sum()}, wrong {(~correct).sum()})\n")
    print(f"Mean confidence — correct: {conf[correct].mean():.3f}")
    print(f"Mean confidence — wrong:   {conf[~correct].mean():.3f}\n")

    print("Accuracy by confidence band:")
    bands = [(0.0, 0.6), (0.6, 0.7), (0.7, 0.85), (0.85, 1.01)]
    for lo, hi in bands:
        m = (conf >= lo) & (conf < hi)
        if m.sum():
            print(f"  [{lo:.2f}, {hi:.2f}):  n={m.sum():2d}  acc={correct[m].mean():.2f}")
        else:
            print(f"  [{lo:.2f}, {hi:.2f}):  n= 0")


if __name__ == "__main__":
    main()
