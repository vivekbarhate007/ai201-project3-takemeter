"""Dataset loading + the canonical train/val/test split.

CRITICAL: both the fine-tuning script and the Groq baseline import
`load_splits()` from here, so they evaluate on the *identical* test set
(same 70/15/15 stratified split, same SEED). This mirrors the notebook,
where a single in-memory split feeds both models.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def load_dataframe() -> pd.DataFrame:
    df = pd.read_csv(config.DATA_CSV)
    if "notes" not in df.columns:
        df["notes"] = ""
    unknown = set(df["label"].unique()) - set(config.LABEL_MAP)
    if unknown:
        raise ValueError(f"Labels in CSV not in LABEL_MAP: {unknown}")
    df["label_id"] = df["label"].map(config.LABEL_MAP).astype(int)
    return df


def load_splits():
    """Return (train_df, val_df, test_df) — 70/15/15 stratified, SEED-fixed."""
    df = load_dataframe()
    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=config.SEED, stratify=df["label_id"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=config.SEED, stratify=temp_df["label_id"]
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


if __name__ == "__main__":
    tr, va, te = load_splits()
    print(f"Train {len(tr)} | Val {len(va)} | Test {len(te)}")
    for name, d in [("train", tr), ("val", va), ("test", te)]:
        print(f"\n{name} distribution:")
        print(d["label"].value_counts().to_string())
