"""
Phase 4, step 1b: clean the generated tickets and split them for training.

Run from the project root, after generate_data.py:
    python finetune/clean_data.py

Steps:
  0. Replace "AI-looking" characters (curly quotes, special dashes) with the
     plain ones customers actually type.
  1. Remove exact duplicates (ignoring case, spaces and punctuation).
  2. Remove near-duplicates (same meaning, slightly different words).
  3. Remove anything too similar to a TEST ticket, so the model never trains
     on the exam questions.
  4. Split into train (90%) and validation (10%), keeping labels balanced.
  5. Write 100 random tickets for you to check by hand.

Outputs (in finetune/data/):
  train.jsonl, val.jsonl, review_sample.csv
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

DATA = Path("finetune/data")
RAW_PATH = DATA / "train_raw.jsonl"
TEST_PATH = Path("evals/data/test_set.csv")

NEAR_DUPLICATE = 0.92   # two training tickets this similar: keep only one
TOO_CLOSE_TO_TEST = 0.85  # a training ticket this similar to a test ticket: drop it
VAL_FRACTION = 0.10
SEED = 42


# Characters LLMs often write but customers rarely type -> plain keyboard versions
PLAIN_CHARACTERS = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",   # curly single quotes
    "\u201c": '"', "\u201d": '"', "\u201e": '"',                   # curly double quotes
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-",   # hyphens and en dash
    "\u2014": "-", "\u2212": "-",                                    # em dash, minus sign
    "\u00a0": " ", "\u202f": " ",                                    # non-breaking spaces
    "\u2026": "...",                                                  # ellipsis
})


def make_plain(text: str) -> str:
    """Use plain keyboard characters, and single spaces."""
    return " ".join(text.translate(PLAIN_CHARACTERS).split())


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def main():
    df = pd.read_json(RAW_PATH, lines=True)
    print(f"Loaded {len(df)} generated tickets")

    # 0. Plain characters
    before = df.text.copy()
    df["text"] = df.text.map(make_plain)
    print(f"Replaced special characters in {(before != df.text).sum()} tickets")

    # 1. Exact duplicates
    df["norm"] = df.text.map(normalize)
    df = df[df.norm.str.len() > 0].drop_duplicates("norm").reset_index(drop=True)
    print(f"After removing exact duplicates: {len(df)}")

    model = SentenceTransformer("all-MiniLM-L6-v2")
    emb = model.encode(df.text.tolist(), normalize_embeddings=True, batch_size=64, show_progress_bar=True)

    # 2. Near-duplicates (greedy: keep the first, drop later ones that are too similar)
    keep = np.ones(len(df), dtype=bool)
    sims = emb @ emb.T
    for i in range(len(df)):
        if keep[i]:
            close = np.where(sims[i, i + 1:] > NEAR_DUPLICATE)[0] + i + 1
            keep[close] = False
    df, emb = df[keep].reset_index(drop=True), emb[keep]
    print(f"After removing near-duplicates: {len(df)}")

    # 3. Too similar to the test set
    test = pd.read_csv(TEST_PATH)
    test_emb = model.encode(test.text.tolist(), normalize_embeddings=True)
    max_sim = (emb @ test_emb.T).max(axis=1)
    leaked = max_sim > TOO_CLOSE_TO_TEST
    print(f"Removed {leaked.sum()} tickets too similar to test tickets")
    df = df[~leaked].reset_index(drop=True)

    # 4. Stratified train / validation split
    val = df.groupby("label", group_keys=False).sample(frac=VAL_FRACTION, random_state=SEED)
    train = df.drop(val.index)
    cols = ["text", "label", "difficulty", "model"]
    train[cols].sample(frac=1, random_state=SEED).to_json(DATA / "train.jsonl", orient="records", lines=True, force_ascii=False)
    val[cols].to_json(DATA / "val.jsonl", orient="records", lines=True, force_ascii=False)

    # 5. Sample for hand review
    sample = df.sample(n=min(100, len(df)), random_state=SEED)[["text", "label", "difficulty"]]
    sample["correct? (y/n)"] = ""
    sample.to_csv(DATA / "review_sample.csv", index=False)

    print(f"\nTrain: {len(train)}  Validation: {len(val)}")
    print("Labels (train):", train.label.value_counts().to_dict())
    print("Difficulty (train):", train.difficulty.value_counts().to_dict())
    print(f"Wrote {DATA}/train.jsonl, val.jsonl and review_sample.csv")


if __name__ == "__main__":
    main()