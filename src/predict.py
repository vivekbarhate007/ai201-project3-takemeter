"""Inference for the fine-tuned TakeMeter classifier.

Provides a reusable `TakeMeterClassifier` and a CLI:

    python3 -m src.predict "Jokic is a top-3 center because his TS% is 62 on huge volume"
    python3 -m src.predict           # interactive prompt loop
"""
import sys

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from . import config


class TakeMeterClassifier:
    def __init__(self, model_dir=config.MODEL_DIR):
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.eval()
        # id2label may be stored as str keys after save; rebuild defensively
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}

    @torch.no_grad()
    def classify(self, text: str):
        enc = self.tokenizer(text, truncation=True, max_length=config.MAX_LENGTH,
                             return_tensors="pt")
        logits = self.model(**enc).logits
        probs = F.softmax(logits, dim=-1)[0]
        idx = int(torch.argmax(probs))
        return {
            "label": self.id2label[idx],
            "confidence": float(probs[idx]),
            "scores": {self.id2label[i]: float(probs[i]) for i in range(len(probs))},
        }


def _print(text, result):
    print(f"\n  Post: {text}")
    print(f"  → {result['label']}  (confidence {result['confidence']:.2%})")
    ordered = sorted(result["scores"].items(), key=lambda kv: -kv[1])
    print("    " + "  ".join(f"{k}: {v:.2f}" for k, v in ordered))


def main():
    clf = TakeMeterClassifier()
    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
        _print(text, clf.classify(text))
        return
    print("TakeMeter — type a post and press enter (Ctrl-C to quit).")
    try:
        while True:
            text = input("\npost> ").strip()
            if text:
                _print(text, clf.classify(text))
    except (KeyboardInterrupt, EOFError):
        print("\nbye")


if __name__ == "__main__":
    main()
