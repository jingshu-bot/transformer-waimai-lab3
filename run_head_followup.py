"""Fixed follow-up: contextual max pooling or attention plus lexical-logit fusion."""

from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from improved_model import ImprovedSentimentTransformer
from run_experiments import train_one, write_json
from run_improvement_study import ImprovedConfig, ROOT, SEEDS, loss_functions
from run_mean_pooling_study import data_fingerprint


@dataclass(frozen=True)
class HeadConfig(ImprovedConfig):
    lexical_fusion: bool = False


def candidates():
    return [
        HeadConfig(group="Q", name="PE scale 0.1; max pooling", position_scale=0.1, pooling="max"),
        HeadConfig(group="R", name="PE scale 0.1; attention and lexical fusion", position_scale=0.1,
                   pooling="attention", lexical_fusion=True),
    ]


def main():
    protocol = {"candidates": [asdict(c) for c in candidates()], "training_seeds": SEEDS,
                "reason": "The prior study selected scaled positions and attention; the simple lexical baseline "
                          "was strong. Test max pooling and a learned lexical-logit fusion separately.",
                "test_policy": "No new test inference or test-based selection",
                "maximum_new_runs": 6}
    write_json(ROOT / "head_followup_protocol.json", protocol)
    fingerprint = data_fingerprint(Path("data/prepared"))
    with np.load("data/prepared/train.npz") as train, np.load("data/prepared/val.npz") as val:
        torch.set_num_threads(4)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tensors = (torch.from_numpy(train["x"]).to(device), torch.from_numpy(train["y"]).to(device),
                   torch.from_numpy(val["x"]).to(device), torch.from_numpy(val["y"]).to(device),
                   val["source_row_id"].copy())
    write_json(ROOT / "head_followup_sources.json", {
        "sha256": {name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
                   for name in ["improved_model.py", "run_head_followup.py"]},
        "data_fingerprint": fingerprint,
    })
    all_results = []
    for seed in SEEDS:
        for base in candidates():
            result = train_one(replace(base, seed=seed), Path("data/prepared"), ROOT / f"seed_{seed}",
                               device, tensors, fingerprint, model_factory=ImprovedSentimentTransformer,
                               loss_factory=loss_functions)
            all_results.append(result)
    write_json(ROOT / "head_followup_results.json", all_results)
    print("COMPLETED: 6 classification-head follow-up runs", flush=True)


if __name__ == "__main__":
    main()
