"""Lock M before checking two additional training seeds against original A."""

from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import torch

from improved_model import ImprovedSentimentTransformer
from run_experiments import Config, train_one, write_json
from run_improvement_study import ROOT, candidates, loss_functions
from run_mean_pooling_study import data_fingerprint


def main():
    selection = json.loads((ROOT / "selected_validation_candidate.json").read_text(encoding="utf-8"))
    assert selection["group"] == "M"
    improved = next(c for c in candidates() if c.group == "M")
    protocol = {"selected_group": "M", "selection_training_seeds": [42, 43, 44],
                "confirmation_training_seeds": [45, 46], "epochs": 20,
                "fixed_config": asdict(improved), "further_candidate_tuning": False,
                "data_policy": "Same train/validation split; this checks training randomness only",
                "test_policy": "No test inference"}
    path = ROOT / "confirmation_protocol.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8")) == protocol
    else:
        write_json(path, protocol)
    fingerprint = data_fingerprint(Path("data/prepared"))
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load("data/prepared/train.npz") as train, np.load("data/prepared/val.npz") as val:
        tensors = (torch.from_numpy(train["x"]).to(device), torch.from_numpy(train["y"]).to(device),
                   torch.from_numpy(val["x"]).to(device), torch.from_numpy(val["y"]).to(device),
                   val["source_row_id"].copy())
    results = []
    for seed in [45, 46]:
        output = ROOT / "confirmation" / f"seed_{seed}"
        control = train_one(Config(seed=seed, label_smoothing=0.1), Path("data/prepared"),
                            output, device, tensors, fingerprint)
        candidate = train_one(replace(improved, seed=seed), Path("data/prepared"),
                              output, device, tensors, fingerprint,
                              model_factory=ImprovedSentimentTransformer, loss_factory=loss_functions)
        assert (candidate["initialization_info"]["reference_common_parameter_sha256"]
                == control["initial_common_parameter_sha256"])
        results.extend([control, candidate])
    write_json(ROOT / "confirmation_results.json", results)
    print("COMPLETED: locked M versus A on additional training seeds 45 and 46", flush=True)


if __name__ == "__main__":
    main()
