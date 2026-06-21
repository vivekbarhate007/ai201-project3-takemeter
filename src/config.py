"""Central configuration for the TakeMeter pipeline.

Mirrors the Colab starter notebook's settings exactly so results are
reproducible whether you run the notebook or these local scripts.
"""
import os

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_CSV = os.path.join(ROOT, "data", "takemeter_dataset.csv")
OUTPUT_DIR = os.path.join(ROOT, "outputs")
MODEL_DIR = os.path.join(OUTPUT_DIR, "takemeter-model")
CONFUSION_PNG = os.path.join(ROOT, "confusion_matrix.png")        # committed artifact
RESULTS_JSON = os.path.join(ROOT, "evaluation_results.json")      # committed artifact

# ── Label taxonomy (keep in sync with planning.md) ─────────────────────────
LABEL_MAP = {
    "analysis": 0,   # evidence-backed structured argument
    "hot_take": 1,   # bold opinion asserted without real support
    "reaction": 2,   # immediate emotional response to an event
}
ID_TO_LABEL = {v: k for k, v in LABEL_MAP.items()}
NUM_LABELS = len(LABEL_MAP)
LABEL_NAMES = [ID_TO_LABEL[i] for i in range(NUM_LABELS)]

# ── Model + hyperparameters (match notebook defaults) ──────────────────────
MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 256
NUM_EPOCHS = 4            # see README: bumped from 3 -> 4 for this dataset size
LEARNING_RATE = 2e-5
TRAIN_BATCH_SIZE = 16
EVAL_BATCH_SIZE = 32
WEIGHT_DECAY = 0.01
WARMUP_STEPS = 50
SEED = 42

# ── Baseline (Groq) ────────────────────────────────────────────────────────
GROQ_MODEL = "llama-3.3-70b-versatile"

os.makedirs(OUTPUT_DIR, exist_ok=True)
