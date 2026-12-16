"""Repeat the original eight conditions on three prespecified fresh training seeds."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from run_experiments import configurations, train_one, write_json


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results_original_ablation_repeat"
OLD_SEEDS = [42, 43, 44]
NEW_SEEDS = [47, 48, 49]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=NEW_SEEDS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--previous-repeat", type=Path, default=None)
    parser.add_argument("--weights-root", type=Path,
                        default=Path("D:/CodexTaskCache/lab3-original-repeat-20261217"))
    args = parser.parse_args()
    new_seeds = args.seeds
    output = args.output.resolve()
    historical_sources = {seed: ROOT / "results_final_ls01" / f"seed_{seed}" for seed in OLD_SEEDS}
    if args.previous_repeat is not None:
        previous = json.loads((args.previous_repeat / "protocol.json").read_text(encoding="utf-8"))
        for seed in previous["new_training_seeds"]:
            assert seed not in historical_sources
            historical_sources[seed] = Path(previous["weights_root"]) / f"seed_{seed}"
    historical_seeds = list(historical_sources)
    if len(set(new_seeds)) != len(new_seeds) or set(new_seeds) & set(historical_seeds):
        parser.error("New seeds must be unique and disjoint from the historical seeds")
    large = args.weights_root.resolve()
    prepared = ROOT / "data/prepared"
    output.mkdir(parents=True, exist_ok=True)
    fingerprint = hashlib.sha256()
    for name in ["train.npz", "val.npz", "vocab.json", "splits.json"]:
        fingerprint.update((prepared / name).read_bytes())
    fingerprint = fingerprint.hexdigest()
    protocol = {
        "study": "Original smoothed A-H, fresh-seed replication without changing the recipe",
        "created_at_local": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "historical_seeds": historical_seeds, "new_training_seeds": new_seeds,
        "new_training_runs": 8 * len(new_seeds), "combined_training_runs": 8 * (len(historical_seeds) + len(new_seeds)),
        "groups": list("ABCDEFGH"), "label_smoothing": 0.1,
        f"configurations_seed{new_seeds[0]}": [asdict(replace(c, seed=new_seeds[0], label_smoothing=0.1))
                                             for c in configurations()],
        "data_fingerprint": fingerprint,
        "weights_root": str(large),
        "selection": "Full 20 epochs each; best validation Macro-F1, tie lower ordinary validation CE",
        "analysis": ("Report historical three seeds, new three seeds, and combined six; retain every group and seed"
                     if args.previous_repeat is None else
                     "Report original three, prior repeat three, new three, and combined nine; retain every group and seed"),
        "rerun_interpretation": "Same seed deterministic reruns should reproduce, fresh seeds measure training variation",
        "test_policy": "No test sample loading, inference, threshold tuning, or test-based selection",
        "unchanged_source_sha256": {name: digest(ROOT / name)
                                    for name in ["model.py", "run_experiments.py"]},
        "old_test_sha256": {name: digest(ROOT / name) for name in
                            ["results_final_test/metrics.json", "results_final_test/model_lock.json"]},
    }
    if args.previous_repeat is not None:
        protocol["historical_sources"] = {str(seed): str(folder) for seed, folder in historical_sources.items()}
        protocol["previous_repeat"] = str(args.previous_repeat.resolve())
    path = output / "protocol.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        assert {k: v for k, v in previous.items() if k != "created_at_local"} == {
            k: v for k, v in protocol.items() if k != "created_at_local"}
    else:
        write_json(path, protocol)
    for seed, source in historical_sources.items():
        for base in configurations():
            old = json.loads((source / base.group / "metrics.json").read_text(encoding="utf-8"))
            assert old["config"] == asdict(replace(base, seed=seed, label_smoothing=0.1))
            assert old["data_fingerprint"] == fingerprint
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(prepared / "train.npz") as train, np.load(prepared / "val.npz") as val:
        tensors = (torch.from_numpy(train["x"]).to(device), torch.from_numpy(train["y"]).to(device),
                   torch.from_numpy(val["x"]).to(device), torch.from_numpy(val["y"]).to(device),
                   val["source_row_id"].copy())
    write_json(output / "environment.json", {
        "torch": torch.__version__, "device": str(device),
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "precision": "float32, TF32 disabled, no AMP", "data_fingerprint": fingerprint,
        "test_evaluated": False,
    })
    results = []
    for seed in new_seeds:
        for base in configurations():
            config = replace(base, seed=seed, label_smoothing=0.1)
            result = train_one(config, prepared, large / f"seed_{seed}", device, tensors, fingerprint)
            results.append(result)
        write_json(output / "partial_results.json", results)
    for name, original_hash in {**protocol["old_test_sha256"], **protocol["unchanged_source_sha256"]}.items():
        assert digest(ROOT / name) == original_hash
    write_json(output / "all_results.json", results)
    print(f"COMPLETE: original A-H, {len(results)} new runs; source and old test unchanged", flush=True)


if __name__ == "__main__":
    main()
