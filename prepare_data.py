"""Clean once, save a stratified split, and fit vocabulary on train only."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import jieba
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def tokenize(text):
    return [word for word in jieba.lcut(text, HMM=False) if word.strip()]


def encode(tokens, vocabulary, max_len):
    ids = [vocabulary.get(word, 1) for word in tokens[:max_len]] or [1]
    return ids + [0] * (max_len - len(ids))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=Path("data/waimai_10k.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/prepared"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-len", type=int, default=40)
    parser.add_argument("--min-freq", type=int, default=2)
    parser.add_argument("--max-vocab", type=int, default=20000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    source = pd.read_csv(args.csv, encoding="utf-8-sig", keep_default_na=False)
    if list(source.columns) != ["label", "review"]:
        raise ValueError("Expected exactly label,review columns")
    source.insert(0, "source_row_id", np.arange(len(source)))
    source["review"] = source["review"].astype(str).str.strip()
    source["label"] = pd.to_numeric(source["label"], errors="coerce")
    valid = source["label"].isin([0, 1]) & source["review"].ne("")
    clean = source.loc[valid].copy()
    clean["label"] = clean["label"].astype(int)
    conflicting_texts = clean.groupby("review")["label"].nunique()
    conflicting_texts = conflicting_texts[conflicting_texts > 1].index
    conflicts = clean[clean["review"].isin(conflicting_texts)]
    clean = clean[~clean["review"].isin(conflicting_texts)]
    before_dedup = len(clean)
    clean = clean.drop_duplicates(subset="review", keep="first")
    train, holdout = train_test_split(
        clean, test_size=0.2, stratify=clean["label"], random_state=args.seed
    )
    val, test = train_test_split(
        holdout, test_size=0.5, stratify=holdout["label"], random_state=args.seed
    )
    parts = {"train": train, "val": val, "test": test}
    text_sets = {name: set(frame["review"]) for name, frame in parts.items()}
    assert not text_sets["train"] & text_sets["val"]
    assert not text_sets["train"] & text_sets["test"]
    assert not text_sets["val"] & text_sets["test"]
    train_tokens = [tokenize(text) for text in train["review"]]
    frequencies = Counter(word for tokens in train_tokens for word in tokens)
    vocabulary = {"<PAD>": 0, "<UNK>": 1}
    for word, count in sorted(frequencies.items(), key=lambda item: (-item[1], item[0])):
        if count >= args.min_freq and len(vocabulary) < args.max_vocab:
            if word not in vocabulary:
                vocabulary[word] = len(vocabulary)
    write_json(args.out / "vocab.json", vocabulary)
    encoded_stats = {}
    for name, frame in parts.items():
        frame.to_json(args.out / f"{name}.jsonl", orient="records", lines=True,
                      force_ascii=False)
        if name == "test":
            # Keep test raw and sealed. Training never loads or encodes it.
            continue
        tokens = train_tokens if name == "train" else [tokenize(t) for t in frame["review"]]
        ids = np.asarray([encode(t, vocabulary, args.max_len) for t in tokens], dtype=np.int64)
        labels = frame["label"].to_numpy(dtype=np.int64)
        np.savez_compressed(args.out / f"{name}.npz", x=ids, y=labels,
                            source_row_id=frame["source_row_id"].to_numpy())
        active = ids[ids != 0]
        encoded_stats[name] = {
            "truncated_fraction": float(np.mean([len(t) > args.max_len for t in tokens])),
            "unknown_fraction_after_truncation": float(np.mean(active == 1)),
            "mean_token_length": float(np.mean([len(t) for t in tokens])),
        }
    splits = {name: frame["source_row_id"].tolist() for name, frame in parts.items()}
    write_json(args.out / "splits.json", splits)
    summary = {
        "source_sha256": hashlib.sha256(args.csv.read_bytes()).hexdigest(),
        "source_rows": len(source), "invalid_or_empty_removed": int((~valid).sum()),
        "conflicting_texts": len(conflicting_texts), "conflicting_rows_removed": len(conflicts),
        "same_label_duplicate_rows_removed": before_dedup - len(clean),
        "clean_rows": len(clean), "seed": args.seed, "max_len": args.max_len,
        "min_freq": args.min_freq, "max_vocab": args.max_vocab,
        "vocab_size": len(vocabulary), "tokenizer": "jieba.lcut(HMM=False)",
        "splits": {name: {"count": len(frame),
                            "labels": {str(k): int(v) for k, v in frame["label"].value_counts().items()}}
                   for name, frame in parts.items()},
        "encoding": encoded_stats,
        "conflict_policy": "Remove all rows whose stripped review has conflicting labels",
        "split_policy": "stratified 80/10/10; ceil for holdout, then split holdout in half",
    }
    write_json(args.out / "data_summary.json", summary)
    write_json(args.out / "removed_conflicts.json", conflicts.to_dict(orient="records"))
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

