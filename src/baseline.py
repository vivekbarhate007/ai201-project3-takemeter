"""Zero-shot baseline: classify the test set with Groq llama-3.3-70b-versatile.

Mirrors Section 5 of the starter notebook. Evaluates on the SAME locked test
split as the fine-tuned model (both import load_splits()).

Requires:  export GROQ_API_KEY=...     (never commit the key)

Outputs:
  - outputs/baseline_test_predictions.csv
  - outputs/baseline_metrics.json

Run:  python3 -m src.baseline
"""
import json
import os
import time

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from . import config
from .data import load_splits

# ── The zero-shot prompt — label definitions copied from planning.md ───────
SYSTEM_PROMPT = """You are classifying comments from r/nba, the basketball subreddit.
Assign each comment to exactly ONE of these three categories.

analysis: a structured argument backed by specific, verifiable evidence — \
statistics, historical comparison, or tactical/film observation. The reasoning \
is actually present, not just a conclusion.
Example: "Boston's defense breaks when you force Tatum to navigate screens — every \
high pick-and-roll got a switch into a mismatch and they scored on 7 of 9 of those."

hot_take: a bold, confident opinion or claim asserted with little or no real \
supporting evidence. A decorative or cherry-picked stat that is there for effect \
rather than as genuine reasoning still counts as a hot_take.
Example: "LeBron is washed. Time to admit it, the guy is a shell of himself."

reaction: an immediate emotional response to a specific event or play — hype, \
despair, shock, joy. Little to no argument; the comment is expressing a feeling \
in the moment.
Example: "WHAT A SHOT. I'm shaking. That was unreal. LETS GOOOO!!!"

Decision rule for borderline cases: if the comment provides specific, verifiable \
evidence that would support the claim even after removing the opinion framing, \
label it analysis. If the evidence is vague, cherry-picked, or decorative, label \
it hot_take. If it is dominated by emotional expression rather than a claim, \
label it reaction.

Respond with ONLY the label name: analysis, hot_take, or reaction.
Do not explain your reasoning. Do not add punctuation."""


def classify_with_groq(client, text):
    try:
        resp = client.chat.completions.create(
            model=config.GROQ_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Classify this comment:\n\n{text}"},
            ],
            temperature=0,
            max_tokens=10,
        )
        raw = resp.choices[0].message.content.strip().lower()
        for label in sorted(config.LABEL_MAP, key=len, reverse=True):
            if raw == label or label in raw:
                return label
        return None
    except Exception as e:
        print(f"API error: {e}")
        return None


def _load_env_file():
    """Minimal .env loader so the key never has to live in shell history."""
    env_path = os.path.join(config.ROOT, ".env")
    if os.path.exists(env_path):
        for line in open(env_path):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def main():
    _load_env_file()
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise SystemExit(
            "GROQ_API_KEY not set. Run:  export GROQ_API_KEY=your_key  then re-run."
        )
    from groq import Groq
    client = Groq(api_key=key)

    _, _, test_df = load_splits()
    print(f"Running zero-shot baseline on {len(test_df)} test examples...")

    preds = []
    for i, (_, row) in enumerate(test_df.iterrows()):
        preds.append(classify_with_groq(client, row["text"]))
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(test_df)}")
        time.sleep(0.1)

    none_count = preds.count(None)
    if none_count:
        print(f"WARNING: {none_count} unparseable responses "
              f"({none_count/len(preds)*100:.1f}%).")

    test_df = test_df.copy()
    test_df["pred_label"] = preds
    test_df["true_label"] = test_df["label"]
    test_df.to_csv(os.path.join(config.OUTPUT_DIR, "baseline_test_predictions.csv"),
                   index=False)

    # Metrics on parseable responses
    valid = [(p, t) for p, t in zip(preds, test_df["label"]) if p is not None]
    pred_ids = [config.LABEL_MAP[p] for p, _ in valid]
    true_ids = [config.LABEL_MAP[t] for _, t in valid]

    acc = accuracy_score(true_ids, pred_ids)
    report = classification_report(true_ids, pred_ids,
                                   target_names=config.LABEL_NAMES,
                                   zero_division=0, output_dict=True)
    cm = confusion_matrix(true_ids, pred_ids, labels=list(range(config.NUM_LABELS)))
    print(f"\nBaseline accuracy: {acc:.3f} "
          f"(on {len(valid)}/{len(test_df)} parseable)\n")
    print(classification_report(true_ids, pred_ids,
                                target_names=config.LABEL_NAMES, zero_division=0))

    with open(os.path.join(config.OUTPUT_DIR, "baseline_metrics.json"), "w") as f:
        json.dump({
            "accuracy": acc,
            "report": report,
            "confusion_matrix": cm.tolist(),
            "labels": config.LABEL_NAMES,
            "parseable": len(valid),
            "test_size": int(len(test_df)),
            "model": config.GROQ_MODEL,
        }, f, indent=2)
    print("Saved outputs/baseline_metrics.json")


if __name__ == "__main__":
    main()
