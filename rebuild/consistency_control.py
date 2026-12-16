"""Matched baseline for the selected consistency/EMA recipe; not another search."""
import json
from search import OUTPUT,LOCAL,run
from consistency_study import CANDIDATES
from train import save


def main():
    confirmation=json.loads((LOCAL/'consistency_confirmation.json').read_text(encoding='utf-8'))
    name=confirmation['selected'];config={**CANDIDATES[name],'rdrop_alpha':0.0,'ema_decay':0.0}
    results=[run({**config,'seed':seed},OUTPUT/'consistency_control'/f'seed_{seed}') for seed in [42,43,44]]
    save(LOCAL/'consistency_controls.json',results)
    print('MATCHED CONTROLS COMPLETE',flush=True)


if __name__=='__main__':main()
