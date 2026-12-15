"""Reuse the three smoothed A runs, then train B-H under the same recipe."""

from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from run_experiments import configurations, write_json


ROOT = Path("results_final_ls01")
SEEDS = [42, 43, 44]
ARTIFACTS = ["best.pt", "config.json", "history.json", "history.jsonl",
             "metrics.json", "val_predictions.npz"]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ROOT.mkdir(exist_ok=True)
    prepared = Path("data/prepared")
    fingerprint = hashlib.sha256()
    for filename in ["train.npz", "val.npz", "vocab.json", "splits.json"]:
        fingerprint.update((prepared / filename).read_bytes())
    data_fingerprint = fingerprint.hexdigest()
    manifest = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running", "training_seeds": SEEDS, "label_smoothing": 0.1,
        "groups": list("ABCDEFGH"), "epochs_per_run": 20,
        "reused_A_runs": 3, "additional_B_to_H_runs": 21,
        "test_evaluated": False, "data_fingerprint": data_fingerprint,
        "run_script_sha256": sha256(Path(__file__)), "reused_sources": {},
    }
    # Verify all reusable controls before starting the new batch.
    for seed in SEEDS:
        source = Path(f"results_regularization_followup/ls_01/seed_{seed}")
        result = json.loads((source / "A/metrics.json").read_text(encoding="utf-8"))
        expected = asdict(replace(configurations()[0], seed=seed, label_smoothing=0.1))
        assert result["config"] == expected
        assert result["data_fingerprint"] == data_fingerprint
        assert result["epochs_completed"] == 20 and not result["test_evaluated"]
        destination = ROOT / f"seed_{seed}" / "A"
        destination.mkdir(parents=True, exist_ok=True)
        hashes = {}
        for filename in ARTIFACTS:
            original, copied = source / "A" / filename, destination / filename
            hashes[filename] = sha256(original)
            if copied.exists():
                assert sha256(copied) == hashes[filename], f"Reuse mismatch: {copied}"
            else:
                shutil.copy2(original, copied)
        provenance = {
            "source_directory": str(source.resolve()), "file_sha256": hashes,
            "source_environment": json.loads((source / "environment.json").read_text(encoding="utf-8")),
            "mode": "Reused completed run; weights and results copied without retraining",
        }
        write_json(destination / "reuse_provenance.json", provenance)
        manifest["reused_sources"][str(seed)] = provenance["source_directory"]
    write_json(ROOT / "manifest.json", manifest)
    all_results = []
    for seed in SEEDS:
        output = ROOT / f"seed_{seed}"
        print(f"FINAL BATCH: seed {seed}; reuse A, train B-H; label_smoothing=0.1", flush=True)
        subprocess.run([
            sys.executable, "-u", "run_experiments.py", "--groups", *list("BCDEFGH"),
            "--seed", str(seed), "--label-smoothing", "0.1", "--output", str(output),
        ], check=True)
        seed_results = []
        for group in "ABCDEFGH":
            result = json.loads((output / group / "metrics.json").read_text(encoding="utf-8"))
            seed_results.append(result)
            all_results.append(result)
        write_json(output / "all_results.json", seed_results)
    write_json(ROOT / "all_results.json", all_results)
    manifest["status"] = "completed"
    manifest["completed_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["completed_runs"] = len(all_results)
    write_json(ROOT / "manifest.json", manifest)
    print("COMPLETED: 8 groups x 3 seeds = 24 runs, with 21 B-H runs added", flush=True)


if __name__ == "__main__":
    main()
