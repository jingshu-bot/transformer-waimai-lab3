"""Read only fixed natural train/validation files; fit vocabulary on train."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import jieba
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def tokenize(text):
    return [w for w in jieba.lcut(text.strip(), HMM=False) if w.strip()]


def load(output):
    parts = {name: [json.loads(line) for line in (ROOT / f"data/prepared/{name}.jsonl").read_text(
        encoding="utf-8").splitlines()] for name in ["train", "val"]}
    assert not {r["source_row_id"] for r in parts["train"]} & {r["source_row_id"] for r in parts["val"]}
    assert not {r["review"].strip() for r in parts["train"]} & {r["review"].strip() for r in parts["val"]}
    tokens = {name: [tokenize(r["review"]) for r in records] for name, records in parts.items()}
    counts = Counter(w for row in tokens["train"] for w in row)
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, count in sorted(counts.items(), key=lambda x: (-x[1], x[0])):
        if count >= 2 and len(vocab) < 20000 and word not in vocab:
            vocab[word] = len(vocab)
    fingerprint = hashlib.sha256()
    arrays = {}
    for name in ["train", "val"]:
        source = ROOT / f"data/prepared/{name}.jsonl"
        fingerprint.update(source.read_bytes())
        sequences = []
        for row in tokens[name]:
            ids = [vocab.get(w, 1) for w in row[:40]] or [1]
            sequences.append(ids + [0] * (40 - len(ids)))
        arrays[name] = (np.array(sequences, dtype=np.int64),
                        np.array([r["label"] for r in parts[name]], dtype=np.int64))
    serialized = json.dumps(vocab, ensure_ascii=False, sort_keys=True).encode()
    fingerprint.update(serialized)
    output.mkdir(parents=True, exist_ok=True)
    (output / "vocab.json").write_bytes(serialized)
    metadata = {"fingerprint": fingerprint.hexdigest(), "vocab_size": len(vocab),
                "train_count": len(parts["train"]), "val_count": len(parts["val"]),
                "vocabulary_source": "train only", "test_read": False,
                "split_policy": "reuse original stratified 80/10/10 split, seed 42",
                "train_row_ids": [r["source_row_id"] for r in parts["train"]],
                "val_row_ids": [r["source_row_id"] for r in parts["val"]]}
    (output / "data_manifest.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return arrays, vocab, metadata
