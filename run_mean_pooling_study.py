"""Train the simple model and freeze rules for the validation subgroup analysis."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import torch

from mean_pooling_baseline import MeanPoolingBaseline
from run_experiments import train_one, write_json


ROOT = Path("results_mean_pooling_study")
SEEDS = [42, 43, 44]


@dataclass(frozen=True)
class BaselineConfig:
    group: str = "I"
    name: str = "Embedding mean pooling classifier"
    optimizer: str = "AdamW"
    dropout: float = 0.2
    weight_decay: float = 0.01
    label_smoothing: float = 0.1
    d_model: int = 128
    max_len: int = 40
    learning_rate: float = 0.001
    batch_size: int = 128
    epochs: int = 20
    seed: int = 42
    gradient_clip: float = 1.0


def data_fingerprint(prepared):
    digest = hashlib.sha256()
    for filename in ["train.npz", "val.npz", "vocab.json", "splits.json"]:
        digest.update((prepared / filename).read_bytes())
    return digest.hexdigest()


def main():
    ROOT.mkdir(exist_ok=True)
    protocol_path = ROOT / "subgroup_protocol.json"
    protocol = {
        "length_bins_before_truncation": [
            {"name": "length_le10", "minimum": 0, "maximum": 10},
            {"name": "length_11_20", "minimum": 11, "maximum": 20},
            {"name": "length_21_40", "minimum": 21, "maximum": 40},
            {"name": "length_gt40", "minimum": 41, "maximum": None},
        ],
        "negation_tokens": ["不", "没", "没有", "未", "别", "无", "不是", "不能", "不会",
                            "从不", "并非", "不太", "不怎么", "不够", "不好", "不行",
                            "不好吃", "不满意", "不推荐", "没到", "没送"],
        "contrast_tokens": ["但是", "但", "不过", "可是", "然而", "却", "虽然", "尽管"],
        "cue_matching": "Exact jieba token membership in the first 40 tokens visible to the model",
        "cue_interpretation": "Lexical cues only; not manually annotated semantic negation/contrast",
        "frozen_before_subgroup_metrics": True,
        "test_evaluated": False,
    }
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text(encoding="utf-8")) == protocol
    else:
        write_json(protocol_path, protocol)
    prepared = Path("data/prepared")
    fingerprint = data_fingerprint(prepared)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(prepared / "train.npz") as train, np.load(prepared / "val.npz") as val:
        tensors = (torch.from_numpy(train["x"]).to(device), torch.from_numpy(train["y"]).to(device),
                   torch.from_numpy(val["x"]).to(device), torch.from_numpy(val["y"]).to(device),
                   val["source_row_id"].copy())
    write_json(ROOT / "environment.json", {
        "started_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
        "torch": torch.__version__, "device": str(device),
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "data_fingerprint": fingerprint, "training_seeds": SEEDS,
        "model": "MeanPoolingBaseline", "test_evaluated": False,
        "selection": "Highest validation Macro-F1; tie: lower ordinary validation CE",
        "source_sha256": {name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
                          for name in ["mean_pooling_baseline.py", "run_experiments.py",
                                       "run_mean_pooling_study.py"]},
    })
    results = []
    for seed in SEEDS:
        config = BaselineConfig(seed=seed)
        result = train_one(config, prepared, ROOT / f"seed_{seed}", device, tensors,
                           fingerprint, model_factory=MeanPoolingBaseline)
        control = json.loads((Path("results_final_ls01") / f"seed_{seed}/A/metrics.json")
                             .read_text(encoding="utf-8"))
        assert (result["initialization_info"]["reference_common_parameter_sha256"]
                == control["initial_common_parameter_sha256"])
        assert result["data_fingerprint"] == control["data_fingerprint"]
        results.append(result)
    write_json(ROOT / "all_results.json", results)
    print("COMPLETED: three simple-model runs; shared random initialization verified", flush=True)


if __name__ == "__main__":
    main()
