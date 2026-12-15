"""Shared fixed protocols and guards for the two follow-up diagnostic studies."""

from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

from run_experiments import write_json
from run_mean_pooling_study import data_fingerprint


ROOT = Path("results_diagnostic_study")
TRAINING_SEEDS = [42, 43, 44]
SHUFFLE_SEEDS = [1201, 1202, 1203, 1204, 1205]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ensure_protocol():
    ROOT.mkdir(exist_ok=True)
    path = ROOT / "protocol.json"
    expected = {
        "training_seeds": TRAINING_SEEDS, "data_fingerprint": data_fingerprint(Path("data/prepared")),
        "shuffle": {
            "groups": ["A", "E", "I"], "shuffle_seeds": SHUFFLE_SEEDS,
            "method": "Permute only the non-PAD IDs after original max_len=40 truncation; "
                      "use identical permutation plans for every checkpoint",
            "metrics": ["ordinary_CE", "accuracy", "macro_f1", "prediction_agreement",
                        "absolute_positive_probability_change"],
            "retrain": False,
            "no_position_checks": "E and I should preserve predictions and probabilities up to floating-point tolerance",
        },
        "depth": {
            "depths": [2, 4], "groups": ["A", "G", "H"], "new_training_runs": 9,
            "epochs": 20, "label_smoothing": 0.1, "reuse_depth2": "results_final_ls01",
            "model_settings": "Original full-model recipe; not the later M improvement candidate",
            "gradient_tracking": "Actual pre-clipping norms per update in newly trained four-layer models",
            "fixed_checkpoint_probe": "For both depths, compute eval-mode training-objective gradients "
                                      "on the same first 512 training rows at the saved best checkpoint. "
                                      "These are not reconstructed epochwise training gradients.",
        },
        "test_policy": "No test sample reads, no test inference, no changes to old test artifacts",
        "old_test_artifact_hashes": {
            str(p): sha256(p) for p in [Path("results_final_test/model_lock.json"),
                                      Path("results_final_test/metrics.json")]
        },
    }
    if path.exists():
        stored = json.loads(path.read_text(encoding="utf-8"))
        assert {k: v for k, v in stored.items() if k != "created_at_local"} == expected
        return stored
    expected["created_at_local"] = datetime.now(timezone(timedelta(hours=8))).isoformat()
    write_json(path, expected)
    return expected


def verify_test_unchanged(protocol):
    for filename, expected in protocol["old_test_artifact_hashes"].items():
        assert sha256(filename) == expected, filename
