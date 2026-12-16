"""Depth diagnostic, not a second chance to select a prettier ablation recipe."""
import json
import numpy as np
import torch
from data import ROOT,load
from train import save
from run_standard import LOCAL,LARGE,BASE,ABLATIONS,run


def main():
    protocol=dict(depth=6,groups=['A','E','F','G','H'],seeds=[42,43,44],new_trainings=12,
                  reason='Two-layer no-LayerNorm improved classification; inspect whether effect differs at the already trained six-layer depth',
                  selection_policy='Do not replace the selected two-layer recipe based on ablation ordering',
                  test_policy='No test access')
    save(LOCAL/'deep_check_protocol.json',protocol)
    torch.set_num_threads(4);arrays,vocab,metadata=load(LOCAL)
    tensors=tuple(torch.from_numpy(a).cuda() for p in ['train','val'] for a in arrays[p])
    results=[]
    selection=json.loads((LOCAL/'depth_selection.json').read_text(encoding='utf-8'))
    for seed in [42,43,44]:
        results.append(dict(group='A',**next(r for r in selection['results'] if r['config']['layers']==6 and r['config']['seed']==seed)))
        for group in ['E','F','G','H']:
            r=run({**BASE,'layers':6,'seed':seed,**ABLATIONS[group]},LARGE/'deep_check'/f'seed_{seed}'/group,tensors,vocab,metadata)
            results.append(dict(group=group,**r))
    save(LOCAL/'deep_check_results.json',results)
    print('DEEP DIAGNOSTIC COMPLETE',flush=True)


if __name__=='__main__':main()
