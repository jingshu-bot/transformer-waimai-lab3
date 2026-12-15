"""Audit leakage boundaries, encodings, pair metrics and saved augmentation runs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from improved_model import ImprovedSentimentTransformer
from prepare_data import tokenize, encode
from run_experiments import evaluate, metrics, seed_everything, write_json


ROOT = Path("results_semantic_augmentation")


def main():
    protocol = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
    augmentation = json.loads((ROOT / "augmentation_samples.json").read_text(encoding="utf-8"))
    diagnostic = json.loads((ROOT / "diagnostic_samples.json").read_text(encoding="utf-8"))
    vocabulary = json.loads(Path("data/prepared/vocab.json").read_text(encoding="utf-8"))
    assert len(augmentation) == 216 and len(diagnostic) == 144
    assert not {r["family"] for r in augmentation} & {r["family"] for r in diagnostic}
    assert not {r["review"] for r in augmentation} & {r["review"] for r in diagnostic}
    original = [json.loads(line) for line in Path("data/prepared/train.jsonl").read_text(encoding="utf-8").splitlines()]
    source_ids = {r["source_row_id"] for r in original}
    val_texts = {json.loads(line)["review"] for line in Path("data/prepared/val.jsonl").read_text(encoding="utf-8").splitlines()}
    unknown = {}
    for name, records in [("augmentation", augmentation), ("diagnostic", diagnostic)]:
        arrays = []
        for record in records:
            assert set(record["anchor_source_row_ids"]) <= source_ids
            assert record["review"] not in val_texts
            tokens = tokenize(record["review"])
            assert tokens == record["tokens"] and len(tokens) <= 40
            assert encode(tokens, vocabulary, 40) == record["ids"]
            arrays.extend(v for v in record["ids"] if v != 0)
        unknown[name] = float(np.mean(np.array(arrays) == 1))
    frame = pd.read_csv(ROOT / "per_seed_comparison.csv")
    details = json.loads((ROOT / "diagnostic_predictions.json").read_text(encoding="utf-8"))
    for seed in [42, 43, 44]:
        for group in ["M", "S", "E", "I"]:
            saved = [r for r in details if r["seed"] == seed and r["group"] == group]
            assert len(saved) == 144
            values = metrics(np.array([r["label"] for r in saved]), np.array([r["prediction"] for r in saved]))
            row = frame[(frame.seed == seed) & (frame.group == group)].iloc[0]
            assert abs(values["accuracy"] - row.diagnostic_accuracy) < 1e-12
            pairs = {r["pair_id"] for r in saved}
            pair_rate = np.mean([all(r["label"] == r["prediction"] for r in saved if r["pair_id"] == pair)
                                 for pair in pairs])
            assert abs(pair_rate - row.pair_both_correct) < 1e-12
    torch.set_num_threads(4)
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load("data/prepared/val.npz") as val:
        x = torch.from_numpy(val["x"]).to(device)
        y = torch.from_numpy(val["y"]).to(device)
        ids = val["source_row_id"].copy()
    for seed in [42, 43, 44]:
        directory = ROOT / f"seed_{seed}/S"
        run = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        history = json.loads((directory / "history.json").read_text(encoding="utf-8"))
        assert len(history) == run["epochs_completed"] == 20
        assert [json.loads(line) for line in (directory / "history.jsonl").read_text(encoding="utf-8").splitlines()] == history
        assert run["best_epoch"] == max(history, key=lambda r: (r["val_macro_f1"], -r["val_loss"]))["epoch"]
        checkpoint = torch.load(directory / "best.pt", map_location=device, weights_only=True)
        model = ImprovedSentimentTransformer(checkpoint["vocab_size"], **checkpoint["config"]).to(device)
        model.load_state_dict(checkpoint["model_state"])
        score, pred, probability = evaluate(model, x, y, 128, nn.CrossEntropyLoss())
        assert abs(score["loss"] - run["validation"]["loss"]) < 1e-6
        with np.load(directory / "val_predictions.npz") as saved:
            np.testing.assert_array_equal(saved["source_row_id"], ids)
            np.testing.assert_array_equal(saved["y_pred"], pred)
            np.testing.assert_allclose(saved["positive_probability"], probability, rtol=1e-5, atol=1e-6)
    write_json(ROOT / "verification.json", {"fixed_template_families_disjoint": True,
                                            "anchors_from_train_only": True,
                                            "diagnostic_metrics_independently_recomputed": True,
                                            "three_augmented_checkpoints_replayed": True,
                                            "unknown_fraction": unknown,
                                            "independent_human_annotation": False})
    print("PASS: template separation, train-only anchors, frozen encoding, pair scores, 60 epoch logs and ordinary CE replay")
    print(json.dumps(unknown))


if __name__ == "__main__":
    main()
