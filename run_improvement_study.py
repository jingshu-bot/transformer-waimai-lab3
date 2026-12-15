"""Prespecified 2x2x2 improvement study; train/validation only."""

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from improved_model import ImprovedSentimentTransformer
from run_experiments import Config, train_one, write_json
from run_mean_pooling_study import data_fingerprint


ROOT = Path("results_improvement_study")
SEEDS = [42, 43, 44]


@dataclass(frozen=True)
class ImprovedConfig(Config):
    label_smoothing: float = 0.1
    position_scale: float = 1.0
    pooling: str = "mean"
    positive_class_weight: float = 1.0


def candidates():
    configs = []
    groups = iter("JKLMNOP")
    for position, pooling, weight in [
        (0.1, "mean", 1.0), (1.0, "attention", 1.0), (1.0, "mean", 1.5),
        (0.1, "attention", 1.0), (0.1, "mean", 1.5),
        (1.0, "attention", 1.5), (0.1, "attention", 1.5),
    ]:
        configs.append(ImprovedConfig(
            group=next(groups), name=f"PE scale {position}; {pooling} pooling; positive weight {weight}",
            position_scale=position, pooling=pooling, positive_class_weight=weight,
        ))
    return configs


def loss_functions(config, device):
    weights = (torch.tensor([1.0, config.positive_class_weight], device=device)
               if config.positive_class_weight != 1.0 else None)
    return nn.CrossEntropyLoss(weight=weights, label_smoothing=config.label_smoothing), nn.CrossEntropyLoss()


def main():
    ROOT.mkdir(exist_ok=True)
    fingerprint = data_fingerprint(Path("data/prepared"))
    old_test_lock = Path("results_final_test/model_lock.json")
    old_test_metrics = Path("results_final_test/metrics.json")
    old_test_hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in [old_test_lock, old_test_metrics]}
    protocol = {
        "study": "Full 2x2x2 factorial: original A plus seven new configurations",
        "factors": {"position_scale": [1.0, 0.1], "pooling": ["mean", "attention"],
                    "positive_class_weight": [1.0, 1.5]},
        "training_seeds": SEEDS, "epochs": 20, "label_smoothing": 0.1,
        "data_fingerprint": fingerprint,
        "candidate_configs_seed42": [asdict(config) for config in candidates()],
        "selection_rule": "Highest 3-seed mean best-epoch validation Macro-F1; tie: lower mean ordinary CE",
        "target_gain_macro_f1_pp": 0.5,
        "test_policy": "Do not load test samples, infer on test, or modify the previous test result",
        "test_artifact_sha256_before_study": old_test_hashes,
    }
    path = ROOT / "protocol.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8")) == protocol
    else:
        write_json(path, protocol)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load("data/prepared/train.npz") as train, np.load("data/prepared/val.npz") as val:
        tensors = (torch.from_numpy(train["x"]).to(device), torch.from_numpy(train["y"]).to(device),
                   torch.from_numpy(val["x"]).to(device), torch.from_numpy(val["y"]).to(device),
                   val["source_row_id"].copy())
    write_json(ROOT / "environment.json", {
        "started_at_local": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "torch": torch.__version__, "device": str(device),
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "source_sha256": {name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
                          for name in ["model.py", "improved_model.py", "run_experiments.py",
                                       "run_improvement_study.py"]},
        "data_fingerprint": fingerprint, "test_evaluated": False,
    })
    all_results = []
    for seed in SEEDS:
        reference = json.loads(Path(f"results_final_ls01/seed_{seed}/A/metrics.json").read_text(encoding="utf-8"))
        for base in candidates():
            config = replace(base, seed=seed)
            result = train_one(config, Path("data/prepared"), ROOT / f"seed_{seed}", device,
                               tensors, fingerprint, model_factory=ImprovedSentimentTransformer,
                               loss_factory=loss_functions)
            assert (result["initialization_info"]["reference_common_parameter_sha256"]
                    == reference["initial_common_parameter_sha256"])
            all_results.append(result)
    for path, original_hash in old_test_hashes.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == original_hash
    write_json(ROOT / "all_results.json", all_results)
    print("COMPLETED: 21 new improvement runs; previous test artifacts unchanged", flush=True)


if __name__ == "__main__":
    main()
