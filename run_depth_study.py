"""Train nine four-layer counterparts to existing two-layer A/G/H controls."""

from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import torch

from diagnostic_protocol import ROOT, TRAINING_SEEDS, ensure_protocol, sha256, verify_test_unchanged
from run_experiments import configurations, train_one, write_json


def main():
    protocol = ensure_protocol()
    prepared = Path("data/prepared")
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(prepared / "train.npz") as train, np.load(prepared / "val.npz") as val:
        tensors = (torch.from_numpy(train["x"]).to(device), torch.from_numpy(train["y"]).to(device),
                   torch.from_numpy(val["x"]).to(device), torch.from_numpy(val["y"]).to(device),
                   val["source_row_id"].copy())
    output = ROOT / "depth"
    output.mkdir(exist_ok=True)
    write_json(output / "environment.json", {
        "torch": torch.__version__, "device": str(device),
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "data_fingerprint": protocol["data_fingerprint"],
        "source_sha256": {name: sha256(name) for name in
                          ["run_experiments.py", "model.py", "diagnostic_protocol.py", "run_depth_study.py"]},
        "test_evaluated": False,
    })
    results = []
    for seed in TRAINING_SEEDS:
        for base in configurations():
            if base.group not in ["A", "G", "H"]:
                continue
            expected_depth2 = asdict(replace(base, seed=seed, label_smoothing=0.1))
            prior = json.loads(Path(f"results_final_ls01/seed_{seed}/{base.group}/metrics.json")
                               .read_text(encoding="utf-8"))
            assert prior["config"] == expected_depth2
            config = replace(base, seed=seed, label_smoothing=0.1, n_layers=4)
            result = train_one(config, prepared, output / f"seed_{seed}", device, tensors,
                               protocol["data_fingerprint"], record_gradients=True)
            results.append(result)
    verify_test_unchanged(protocol)
    write_json(output / "all_results.json", results)
    print("COMPLETED: 9 four-layer runs; original two-layer controls reused; test unchanged", flush=True)


if __name__ == "__main__":
    main()
