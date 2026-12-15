"""Run the eight agreed experiments; select using validation Macro-F1 only."""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import random
import time

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import precision_recall_fscore_support
import torch
from torch import nn

from model import SentimentTransformer


@dataclass(frozen=True)
class Config:
    group: str = "A"
    name: str = "Full model"
    optimizer: str = "AdamW"
    dropout: float = 0.2
    weight_decay: float = 0.01
    label_smoothing: float = 0.0
    positional: bool = True
    n_heads: int = 4
    residual: bool = True
    layernorm: bool = True
    d_model: int = 128
    d_ff: int = 256
    n_layers: int = 2
    max_len: int = 40
    learning_rate: float = 0.001
    batch_size: int = 128
    epochs: int = 20
    seed: int = 42
    gradient_clip: float = 1.0


def configurations():
    base = Config()
    return [
        base,
        replace(base, group="B", name="Adam optimizer", optimizer="Adam"),
        replace(base, group="C", name="No dropout", dropout=0.0),
        replace(base, group="D", name="No weight decay", weight_decay=0.0),
        replace(base, group="E", name="No positional encoding", positional=False),
        replace(base, group="F", name="Single attention head", n_heads=1),
        replace(base, group="G", name="No residual connections", residual=False),
        replace(base, group="H", name="No layer normalization", layernorm=False),
    ]


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def metrics(labels, predictions):
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", pos_label=1, zero_division=0
    )
    macro = precision_recall_fscore_support(
        labels, predictions, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision), "recall": float(recall), "f1": float(f1),
        "macro_precision": float(macro[0]), "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            labels, predictions, labels=[0, 1], target_names=["negative", "positive"],
            output_dict=True, zero_division=0,
        ),
    }


@torch.inference_mode()
def evaluate(model, x, y, batch_size, criterion):
    model.eval()
    loss_sum = torch.zeros((), device=x.device)
    predictions = []
    probabilities = []
    for start in range(0, len(y), batch_size):
        logits = model(x[start:start + batch_size])
        loss_sum += criterion(logits, y[start:start + batch_size]) * len(logits)
        predictions.append(logits.argmax(dim=-1))
        probabilities.append(logits.softmax(dim=-1)[:, 1])
    predicted = torch.cat(predictions).cpu().numpy()
    positive_probability = torch.cat(probabilities).cpu().numpy()
    scores = metrics(y.cpu().numpy(), predicted)
    scores["loss"] = loss_sum.item() / len(y)
    return scores, predicted, positive_probability


def common_initialization_hash(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        if name.endswith("encoding") or ".norm" in name:
            continue
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def make_loss_functions(label_smoothing):
    """Only the training objective is smoothed; validation CE stays comparable."""
    return nn.CrossEntropyLoss(label_smoothing=label_smoothing), nn.CrossEntropyLoss()


def train_one(config, prepared, output, device, tensors, data_fingerprint,
              model_factory=SentimentTransformer, loss_factory=None, record_gradients=False,
              batch_mixer=None):
    group_dir = output / config.group
    group_dir.mkdir(parents=True, exist_ok=True)
    if (group_dir / "metrics.json").exists():
        saved = json.loads((group_dir / "metrics.json").read_text(encoding="utf-8"))
        saved_config = {"label_smoothing": 0.0, **saved["config"]}
        if saved_config != asdict(config) or saved["data_fingerprint"] != data_fingerprint:
            raise RuntimeError(f"Existing result configuration mismatch: {group_dir}")
        print(f"SKIP completed group {config.group}", flush=True)
        return saved
    seed_everything(config.seed)
    torch.cuda.reset_peak_memory_stats() if device.type == "cuda" else None
    vocab_size = len(json.loads((prepared / "vocab.json").read_text(encoding="utf-8")))
    model = model_factory(vocab_size, **asdict(config)).to(device)
    initial_hash = common_initialization_hash(model)
    optimizer_class = torch.optim.AdamW if config.optimizer == "AdamW" else torch.optim.Adam
    optimizer = optimizer_class(model.parameters(), lr=config.learning_rate,
                                weight_decay=config.weight_decay)
    train_criterion, val_criterion = (
        make_loss_functions(config.label_smoothing) if loss_factory is None
        else loss_factory(config, device)
    )
    x_train, y_train, x_val, y_val, val_source_rows = tensors
    write_json(group_dir / "config.json", asdict(config))
    # A partially completed group is restarted; discard only its incomplete log.
    (group_dir / "history.jsonl").write_text("", encoding="utf-8")
    history = []
    best_key = (-float("inf"), -float("inf"))
    best_epoch = None
    started = time.perf_counter()
    print(f"START {config.group}: {config.name} | samples={len(y_train)} "
          f"batch={config.batch_size} epochs={config.epochs}", flush=True)
    for epoch in range(1, config.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        order = torch.randperm(
            len(y_train), generator=torch.Generator().manual_seed(config.seed + epoch)
        ).to(device)
        total_loss = torch.zeros((), device=device)
        total_unsmoothed_loss = torch.zeros((), device=device)
        total_correct = torch.zeros((), device=device)
        gradient_norms = [] if record_gradients else None
        for start in range(0, len(y_train), config.batch_size):
            index = order[start:start + config.batch_size]
            batch_x, batch_y = x_train[index], y_train[index]
            if batch_mixer is not None:
                batch_x, batch_y = batch_mixer(batch_x, batch_y, epoch, start)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = train_criterion(logits, batch_y)
            loss.backward()
            # The same clipping rule applies to every configuration.
            gradient_norm = nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip,
                                                     error_if_nonfinite=True)
            if gradient_norms is not None:
                gradient_norms.append(gradient_norm.detach())
            optimizer.step()
            total_loss += loss.detach() * len(index)
            total_unsmoothed_loss += val_criterion(logits.detach(), batch_y) * len(index)
            total_correct += (logits.detach().argmax(-1) == batch_y).sum()
        val_scores, _, _ = evaluate(model, x_val, y_val, config.batch_size, val_criterion)
        record = {
            "epoch": epoch, "train_loss": total_loss.item() / len(y_train),
            "train_unsmoothed_loss": total_unsmoothed_loss.item() / len(y_train),
            "train_accuracy": total_correct.item() / len(y_train),
            **{f"val_{key}": value for key, value in val_scores.items()
               if isinstance(value, (int, float))},
            "seconds": time.perf_counter() - epoch_start,
        }
        if gradient_norms is not None:
            norms = torch.stack(gradient_norms).cpu().numpy()
            record.update({
                "preclip_gradient_norm_mean": float(np.mean(norms)),
                "preclip_gradient_norm_median": float(np.median(norms)),
                "preclip_gradient_norm_p95": float(np.percentile(norms, 95)),
                "preclip_gradient_norm_max": float(np.max(norms)),
                "gradient_clipped_fraction": float(np.mean(norms > config.gradient_clip)),
            })
        if not all(np.isfinite(v) for v in record.values()):
            raise RuntimeError(f"Nonfinite training/validation metric in {config.group}")
        history.append(record)
        with (group_dir / "history.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        key = (val_scores["macro_f1"], -val_scores["loss"])
        if key > best_key:
            best_key = key
            best_epoch = epoch
            torch.save({
                "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "config": asdict(config), "epoch": epoch, "val_metrics": val_scores,
                "vocab_size": vocab_size, "data_fingerprint": data_fingerprint,
                "model_class": type(model).__name__,
            }, group_dir / "best.pt")
        print(f"{config.group} epoch {epoch:02d}/{config.epochs}: "
              f"train_loss={record['train_loss']:.4f} val_loss={val_scores['loss']:.4f} "
              f"val_acc={val_scores['accuracy']:.4f} val_macro_f1={val_scores['macro_f1']:.4f} "
              f"time={record['seconds']:.1f}s", flush=True)
    elapsed = time.perf_counter() - started
    checkpoint = torch.load(group_dir / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    scores, predicted, probabilities = evaluate(model, x_val, y_val, config.batch_size, val_criterion)
    assert abs(scores["macro_f1"] - best_key[0]) < 1e-12
    np.savez_compressed(group_dir / "val_predictions.npz", y_true=y_val.cpu().numpy(),
                        y_pred=predicted, positive_probability=probabilities,
                        source_row_id=val_source_rows)
    result = {
        "config": asdict(config), "best_epoch": best_epoch,
        "validation": scores, "epochs_completed": len(history),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "initial_common_parameter_sha256": initial_hash,
        "data_fingerprint": data_fingerprint,
        "training_seconds": elapsed,
        "peak_gpu_allocated_mb": (torch.cuda.max_memory_allocated() / 1024**2
                                   if device.type == "cuda" else None),
        "test_evaluated": False,
        "model_class": type(model).__name__,
        "initialization_info": getattr(model, "initialization_info", None),
        "training_class_weights": (train_criterion.weight.detach().cpu().tolist()
                                   if train_criterion.weight is not None else None),
        "gradient_tracking": ("Per-update total L2 norm before clipping; summarized per epoch"
                              if record_gradients else "Not recorded during training"),
        "loss_definitions": {
            "train_loss": "Cross-entropy with configured label_smoothing and class weights; train mode",
            "train_unsmoothed_loss": "Ordinary cross-entropy on the same train-mode logits",
            "validation_loss": "Ordinary cross-entropy, label_smoothing=0; eval mode",
        },
    }
    write_json(group_dir / "metrics.json", result)
    write_json(group_dir / "history.json", history)
    print(f"DONE {config.group}: best_epoch={best_epoch}, macro_f1={scores['macro_f1']:.4f}",
          flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--groups", nargs="+", choices=list("ABCDEFGH"), default=list("ABCDEFGH"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=None,
                        help="Override dropout except for group C, which stays at zero")
    parser.add_argument("--seed", type=int, default=42,
                        help="Training seed; the saved data split remains fixed")
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--d-ff", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--weight-decay", type=float, default=None,
                        help="Override weight decay except group D, which stays at zero")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.dropout is not None and not 0.0 <= args.dropout < 1.0:
        parser.error("--dropout must be in [0, 1)")
    if args.d_model <= 0 or args.d_model % 4 or args.d_ff <= 0 or args.learning_rate <= 0:
        parser.error("--d-model must be a positive multiple of 4; d-ff and learning-rate must be positive")
    if not 0.0 <= args.label_smoothing < 1.0:
        parser.error("--label-smoothing must be in [0, 1)")
    if args.weight_decay is not None and args.weight_decay < 0:
        parser.error("--weight-decay must be nonnegative")
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    args.output.mkdir(parents=True, exist_ok=True)
    summary = json.loads((args.prepared / "data_summary.json").read_text(encoding="utf-8"))
    if summary["max_len"] != 40 or summary["seed"] != 42:
        raise ValueError("Prepared data must use max_len=40 and seed=42")
    data_hash = hashlib.sha256()
    for filename in ["train.npz", "val.npz", "vocab.json", "splits.json"]:
        data_hash.update((args.prepared / filename).read_bytes())
    data_fingerprint = data_hash.hexdigest()
    with np.load(args.prepared / "train.npz") as train, np.load(args.prepared / "val.npz") as val:
        tensors = (torch.from_numpy(train["x"]).to(device), torch.from_numpy(train["y"]).to(device),
                   torch.from_numpy(val["x"]).to(device), torch.from_numpy(val["y"]).to(device),
                   val["source_row_id"])
    versions = {name: importlib.metadata.version(name)
                for name in ["torch", "numpy", "pandas", "scikit-learn", "jieba", "matplotlib"]}
    environment = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": versions, "device": str(device),
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "cuda_runtime": torch.version.cuda,
        "deterministic_algorithms": True, "precision": "float32; TF32 disabled; no AMP",
        "torch_num_threads": torch.get_num_threads(), "data_fingerprint": data_fingerprint,
        "selection_rule": "Highest validation Macro-F1; tie: lower validation CE loss",
        "test_policy": "No test data is loaded by this program",
        "validation_loss": "Ordinary cross-entropy; label_smoothing=0",
        "source_sha256": {
            filename: hashlib.sha256(Path(filename).read_bytes()).hexdigest()
            for filename in ["model.py", "prepare_data.py", "run_experiments.py"]
        },
    }
    write_json(args.output / "environment.json", environment)
    print(json.dumps(environment, ensure_ascii=False, indent=2), flush=True)
    configurations_to_run = [replace(
                                c, epochs=args.epochs, batch_size=args.batch_size,
                                seed=args.seed,
                                d_model=args.d_model, d_ff=args.d_ff,
                                learning_rate=args.learning_rate,
                                label_smoothing=args.label_smoothing,
                                weight_decay=(args.weight_decay
                                              if args.weight_decay is not None and c.group != "D"
                                              else c.weight_decay),
                                dropout=(args.dropout if args.dropout is not None and c.group != "C"
                                         else c.dropout),
                             )
                             for c in configurations() if c.group in args.groups]
    for config in configurations_to_run:
        train_one(config, args.prepared, args.output, device, tensors, data_fingerprint)
    results = [json.loads((args.output / c.group / "metrics.json").read_text(encoding="utf-8"))
               for c in configurations_to_run]
    write_json(args.output / "all_results.json", results)
    print("ALL REQUESTED GROUPS COMPLETED", flush=True)


if __name__ == "__main__":
    main()
