"""Three fixed regularization candidates, train/validation only; no ablation cherry-picking."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from search import BASE,OUTPUT,LOCAL,run
from train import save
from data import ROOT

CANDIDATES={
 'T01':{**BASE,'norm_order':'post','pooling':'mean','layers':2,'dropout':0.2,'label_smoothing':0.1,
        'learning_rate':0.001,'rdrop_alpha':0.5,'ema_decay':0.0},
 'T02':{**BASE,'norm_order':'post','pooling':'mean','layers':2,'dropout':0.2,'label_smoothing':0.1,
        'learning_rate':0.001,'rdrop_alpha':0.0,'ema_decay':0.99},
 'T03':{**BASE,'norm_order':'post','pooling':'mean','layers':2,'dropout':0.2,'label_smoothing':0.1,
        'learning_rate':0.001,'rdrop_alpha':0.5,'ema_decay':0.99},
}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['screen','confirm']);args=parser.parse_args()
    path=LOCAL/'consistency_protocol.json'
    protocol=dict(candidates=CANDIDATES,seeds=[42,43,44],selection='Top seed42 full-model Macro-F1; confirm on 43,44',
                  test_policy='No test reads or inference',
                  model_selection='EMA weights only when EMA configured; no choice between raw and EMA by validation',
                  old_test_hashes={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in
                     ['results_final_test/metrics.json','results_final_test/model_lock.json']})
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==protocol
    else:save(path,protocol)
    if args.phase=='screen':
        results=[dict(candidate=name,**run({**config,'seed':42},OUTPUT/'consistency'/name/'seed_42')) for name,config in CANDIDATES.items()]
        selected=max(results,key=lambda r:(r['validation']['macro_f1'],-r['validation']['loss']))['candidate']
        save(LOCAL/'consistency_screen.json',dict(results=results,selected=selected));print('SELECTED',selected,flush=True)
    else:
        stored=json.loads((LOCAL/'consistency_screen.json').read_text(encoding='utf-8'));selected=stored['selected']
        results=[next(r for r in stored['results'] if r['candidate']==selected)]
        for seed in [43,44]:results.append(dict(candidate=selected,**run({**CANDIDATES[selected],'seed':seed},OUTPUT/'consistency'/selected/f'seed_{seed}')))
        aggregate={k+'_mean':float(np.mean([r['validation'][k] for r in results])) for k in ['accuracy','recall','macro_f1','loss']}
        aggregate['macro_f1_std']=float(np.std([r['validation']['macro_f1'] for r in results],ddof=1))
        save(LOCAL/'consistency_confirmation.json',dict(selected=selected,results=results,aggregate=aggregate))
        print(selected,aggregate,flush=True)
    for n,h in protocol['old_test_hashes'].items():assert hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h


if __name__=='__main__':main()
