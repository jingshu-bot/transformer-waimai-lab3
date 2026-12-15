"""One held-out test inference pass for the locked full Transformer."""

from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import torch
from torch import nn

from model import SentimentTransformer
from prepare_data import encode, tokenize
from run_experiments import metrics, seed_everything, write_json


ROOT = Path("results_final_test")
SELECTED = Path("results_final_ls01/seed_42/A")
PREPARED = Path("data/prepared")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def local_time():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def main():
    ROOT.mkdir(exist_ok=True)
    if (ROOT / "metrics.json").exists():
        saved = json.loads((ROOT / "metrics.json").read_text(encoding="utf-8"))
        print("CACHED: final test already evaluated; no additional inference pass", flush=True)
        print(json.dumps(saved["test"], ensure_ascii=False, indent=2), flush=True)
        return
    state_path = ROOT / "evaluation_state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state["status"] == "evaluating":
            raise RuntimeError("A test inference pass was started. Inspect saved artifacts before retrying.")
    validation_result = json.loads((SELECTED / "metrics.json").read_text(encoding="utf-8"))
    checkpoint_path = SELECTED / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    assert config == validation_result["config"]
    assert config["group"] == "A" and config["seed"] == 42 and config["label_smoothing"] == 0.1
    assert all(config[key] for key in ["positional", "residual", "layernorm"])
    assert config["n_heads"] == 4 and config["n_layers"] == 2
    assert checkpoint["epoch"] == validation_result["best_epoch"] == 2
    fingerprint = hashlib.sha256()
    for filename in ["train.npz", "val.npz", "vocab.json", "splits.json"]:
        fingerprint.update((PREPARED / filename).read_bytes())
    assert fingerprint.hexdigest() == checkpoint["data_fingerprint"]
    provenance = json.loads((SELECTED / "reuse_provenance.json").read_text(encoding="utf-8"))
    assert digest(Path("model.py")) == provenance["source_environment"]["source_sha256"]["model.py"]
    assert digest(checkpoint_path) == provenance["file_sha256"]["best.pt"]
    lock = {
        "locked_at_local": local_time(), "timezone": "Asia/Shanghai", "model": "SentimentTransformer",
        "config": config, "selected_epoch": checkpoint["epoch"],
        "checkpoint_source": str(checkpoint_path.resolve()), "checkpoint_sha256": digest(checkpoint_path),
        "model_code_sha256": digest(Path("model.py")),
        "evaluation_code_sha256": digest(Path(__file__)),
        "vocabulary_sha256": digest(PREPARED / "vocab.json"),
        "training_data_fingerprint": checkpoint["data_fingerprint"],
        "decision": "Use complete required Transformer architecture with adopted label smoothing 0.1; "
                    "fix training seed 42 and the best validation Macro-F1 checkpoint before test access",
        "decision_uses_test_results": False,
        "prediction_rule": "argmax of two logits; no test threshold tuning",
        "evaluation_loss": "Ordinary cross-entropy, label_smoothing=0",
        "validation": validation_result["validation"],
    }
    lock_path = ROOT / "model_lock.json"
    if lock_path.exists():
        existing = json.loads(lock_path.read_text(encoding="utf-8"))
        for key in ["config", "selected_epoch", "checkpoint_sha256", "model_code_sha256", "vocabulary_sha256"]:
            assert existing[key] == lock[key]
        lock = existing
    else:
        # The selection is persisted before opening the held-out test file.
        write_json(lock_path, lock)
    write_json(state_path, {"status": "locked", "model_lock_sha256": digest(lock_path),
                            "test_inference_passes": 0, "updated_at_local": local_time()})

    test_path = PREPARED / "test.jsonl"
    reviews = [json.loads(line) for line in test_path.read_text(encoding="utf-8").splitlines()]
    split_ids = json.loads((PREPARED / "splits.json").read_text(encoding="utf-8"))
    assert len(reviews) == 1198
    assert [row["source_row_id"] for row in reviews] == split_ids["test"]
    test_texts = {row["review"] for row in reviews}
    assert len(test_texts) == len(reviews)
    overlap_checks = {}
    for part in ["train", "val"]:
        existing = [json.loads(line) for line in (PREPARED / f"{part}.jsonl").read_text(
            encoding="utf-8").splitlines()]
        overlap_checks[f"{part}_test_text_overlap"] = len(test_texts & {row["review"] for row in existing})
        assert overlap_checks[f"{part}_test_text_overlap"] == 0
        assert not set(split_ids[part]) & set(split_ids["test"])
    vocabulary = json.loads((PREPARED / "vocab.json").read_text(encoding="utf-8"))
    assert len(vocabulary) == checkpoint["vocab_size"] == 4165
    token_lists = [tokenize(row["review"]) for row in reviews]
    x = np.asarray([encode(tokens, vocabulary, config["max_len"]) for tokens in token_lists], dtype=np.int64)
    y = np.asarray([row["label"] for row in reviews], dtype=np.int64)
    ids = np.asarray([row["source_row_id"] for row in reviews], dtype=np.int64)
    assert np.sum(y == 0) == 798 and np.sum(y == 1) == 400
    assert x.shape == (1198, 40) and np.all(np.sum(x != 0, axis=1) > 0)
    np.savez_compressed(ROOT / "encoded_test.npz", x=x, y=y, source_row_id=ids)
    seed_everything(42)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SentimentTransformer(checkpoint["vocab_size"], **config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    tensor = torch.from_numpy(x).to(device)
    write_json(state_path, {"status": "evaluating", "model_lock_sha256": digest(lock_path),
                            "test_inference_passes": 1, "started_at_local": local_time()})
    logits_parts = []
    with torch.inference_mode():
        for start in range(0, len(y), config["batch_size"]):
            logits_parts.append(model(tensor[start:start + config["batch_size"]]).cpu())
    logits = torch.cat(logits_parts)
    assert logits.shape == (1198, 2) and torch.isfinite(logits).all()
    probabilities = logits.double().softmax(dim=-1).numpy()
    predicted = logits.argmax(dim=-1).numpy()
    np.savez_compressed(ROOT / "test_predictions.npz", logits=logits.numpy(), probabilities=probabilities,
                        y_true=y, y_pred=predicted, source_row_id=ids)
    test_scores = metrics(y, predicted)
    test_scores["loss"] = nn.CrossEntropyLoss()(logits.double(), torch.from_numpy(y)).item()
    test_scores["correct"] = int(np.sum(predicted == y))
    test_scores["errors"] = int(np.sum(predicted != y))
    test_scores["count"] = len(y)
    details = pd.DataFrame({
        "source_row_id": ids, "label": y, "prediction": predicted,
        "positive_probability": probabilities[:, 1],
        "predicted_class_probability": probabilities[np.arange(len(y)), predicted],
        "correct": predicted == y, "token_length_before_truncation": [len(t) for t in token_lists],
        "was_truncated": [len(t) > config["max_len"] for t in token_lists],
        "review": [row["review"] for row in reviews],
        "visible_tokens": [" ".join(t[:config["max_len"]]) for t in token_lists],
    })
    details.to_csv(ROOT / "test_predictions.csv", index=False, encoding="utf-8-sig")
    details[~details["correct"]].to_csv(ROOT / "test_errors.csv", index=False, encoding="utf-8-sig")
    for true_label, predicted_label, name in [(0, 1, "negative_as_positive"), (1, 0, "positive_as_negative")]:
        examples = details[(details["label"] == true_label) & (details["prediction"] == predicted_label)]
        examples = examples.sort_values("predicted_class_probability", ascending=False).head(3)
        examples.to_json(ROOT / f"examples_{name}.json", orient="records", force_ascii=False, indent=2)
    shutil.copy2(checkpoint_path, ROOT / "final_model.pt")
    shutil.copy2(PREPARED / "vocab.json", ROOT / "vocab.json")
    result = {
        "evaluated_at_local": local_time(), "model_lock": lock,
        "test_evaluated": True, "test_inference_passes": 1, "test": test_scores,
        "validation_of_same_checkpoint": validation_result["validation"],
        "test_minus_validation_accuracy_pp": 100 * (test_scores["accuracy"] - validation_result["validation"]["accuracy"]),
        "test_minus_validation_macro_f1_pp": 100 * (test_scores["macro_f1"] - validation_result["validation"]["macro_f1"]),
        "test_source_sha256": digest(test_path), "overlap_checks": overlap_checks,
        "test_preprocessing": {
            "max_len": config["max_len"], "vocab_size": len(vocabulary),
            "truncated_count": int(sum(len(t) > config["max_len"] for t in token_lists)),
            "unknown_fraction_of_visible_tokens": float(np.mean(x[x != 0] == 1)),
            "tokenizer": "jieba.lcut(HMM=False)", "vocabulary_refit": False,
        },
        "device": str(device), "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
    }
    write_json(ROOT / "metrics.json", result)
    write_json(state_path, {"status": "completed", "model_lock_sha256": digest(lock_path),
                            "test_inference_passes": 1, "completed_at_local": local_time()})
    print(json.dumps(test_scores, ensure_ascii=False, indent=2), flush=True)
    print("COMPLETED: locked full A / seed 42 / epoch 2; one test inference pass", flush=True)


if __name__ == "__main__":
    main()
