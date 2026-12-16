"""Keep portable run evidence locally while large checkpoints stay on D drive."""
import hashlib
import json
from pathlib import Path
import shutil
from search import OUTPUT,LOCAL
from train import save


def main():
    records=[]
    for metric in sorted(OUTPUT.rglob('metrics.json')):
        folder=metric.parent
        destination=LOCAL/'run_records'/folder.relative_to(OUTPUT)
        destination.mkdir(parents=True,exist_ok=True)
        for filename in ['metrics.json','history.json','config.json','predictions.npz','vocab.json']:
            if (folder/filename).exists():shutil.copy2(folder/filename,destination/filename)
        checkpoint=folder/'best.pt'
        records.append(dict(relative_run=str(folder.relative_to(OUTPUT)),checkpoint_path=str(checkpoint),
                            checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                            local_evidence=str(destination)))
    assert len(records)==45
    save(LOCAL/'artifact_manifest.json',dict(runs=records,run_count=45,
         large_checkpoint_policy='Original checkpoints on D drive; selected architecture checkpoint copied to local selected folder',
         source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}))
    print('Archived configs, logs, vocabularies and predictions for all 45 runs; checkpoint SHA-256 manifest saved')


if __name__=='__main__':main()
