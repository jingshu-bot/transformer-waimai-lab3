"""Bounded, registered search. Rank full models on validation only, then ablate."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import copy
import numpy as np
import torch
from torch import nn
from data import ROOT,tokenize
from train import DEFAULT,CHANGES,seed_all,save,scores
from search_model import ResearchClassifier

OUTPUT=Path('D:/CodexTaskCache/lab3-search-20261217')
LOCAL=ROOT/'rebuild/search_results'
BASE={**DEFAULT,'max_epochs':25,'patience':4,'norm_order':'pre','position_kind':'sinusoidal',
      'pooling':'mean','positive_weight':1.0,'min_freq':2,'label_smoothing':0.05}
CANDIDATES={
 'S01':{}, 'S02':{'pooling':'cls'}, 'S03':{'pooling':'meanmax'},
 'S04':{'position_kind':'learned','position_scale':1.0},
 'S05':{'position_kind':'learned','position_scale':1.0,'pooling':'meanmax'},
 'S06':{'layers':2,'width':64,'ff_width':128,'dropout':0.2,'pooling':'meanmax'},
 'S07':{'dropout':0.2,'learning_rate':0.0001},
 'S08':{'positive_weight':1.25},
 'S09':{'min_freq':1,'pooling':'meanmax','dropout':0.2},
 'S10':{'min_freq':1,'position_kind':'learned','position_scale':1.0,'dropout':0.2},
 'S11':{'norm_order':'post','position_kind':'learned','position_scale':1.0,'pooling':'meanmax'},
 'S12':{'dropout':0.2,'pooling':'meanmax','learning_rate':0.001},
}


def data(min_freq):
    records={p:[json.loads(line) for line in (ROOT/f'data/prepared/{p}.jsonl').read_text(encoding='utf-8').splitlines()] for p in ['train','val']}
    assert not {r['review'].strip() for r in records['train']} & {r['review'].strip() for r in records['val']}
    from collections import Counter
    tokens={p:[tokenize(r['review']) for r in rows] for p,rows in records.items()}
    count=Counter(w for r in tokens['train'] for w in r);vocab={'<PAD>':0,'<UNK>':1}
    for word,n in sorted(count.items(),key=lambda v:(-v[1],v[0])):
        if n>=min_freq and word not in vocab and len(vocab)<20000:vocab[word]=len(vocab)
    arrays={}
    for p in tokens:
        encoded=[]
        for row in tokens[p]:
            ids=[vocab.get(w,1) for w in row[:40]] or [1];encoded.append(ids+[0]*(40-len(ids)))
        arrays[p]=(np.array(encoded,dtype=np.int64),np.array([r['label'] for r in records[p]],dtype=np.int64))
    digest=hashlib.sha256()
    for p in records:digest.update((ROOT/f'data/prepared/{p}.jsonl').read_bytes())
    digest.update(json.dumps(vocab,ensure_ascii=False,sort_keys=True).encode())
    return arrays,vocab,digest.hexdigest(),[r['source_row_id'] for r in records['val']]


@torch.inference_mode()
def evaluate(model,x,y):
    model.eval();logits=torch.cat([model(batch) for batch in x.split(128)])
    return {**scores(y.cpu().numpy(),logits.argmax(-1).cpu().numpy()),
            'loss':nn.CrossEntropyLoss()(logits,y).item()},logits.cpu().numpy()


def run(config,folder):
    folder.mkdir(parents=True,exist_ok=True)
    arrays,vocab,fingerprint,ids=data(config['min_freq'])
    if (folder/'metrics.json').exists():
        result=json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
        assert result['config']==config and result['fingerprint']==fingerprint
        return result
    seed_all(config['seed']);torch.set_num_threads(4);device=torch.device('cuda')
    tx,ty,vx,vy=[torch.from_numpy(a).to(device) for p in ['train','val'] for a in arrays[p]]
    model=ResearchClassifier(len(vocab),config).to(device);initial=model.shared_initial_hash()
    ema=copy.deepcopy(model).eval() if config.get('ema_decay',0)>0 else None
    if ema is not None:
        for parameter in ema.parameters():parameter.requires_grad_(False)
    optimizer=(torch.optim.AdamW if config['optimizer']=='AdamW' else torch.optim.Adam)(
        model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    weight=torch.tensor([1.0,config['positive_weight']],device=device) if config['positive_weight']!=1 else None
    criterion=nn.CrossEntropyLoss(weight=weight,label_smoothing=config['label_smoothing'])
    steps=math.ceil(len(ty)/config['batch_size']);total=steps*config['max_epochs'];warm=max(1,int(total*config['warmup_fraction']))
    step=0;bad=0;best=(-float('inf'),-float('inf'));history=[];started=time.perf_counter()
    save(folder/'config.json',config);save(folder/'vocab.json',vocab)
    for epoch in range(1,config['max_epochs']+1):
        model.train();total_loss=torch.zeros((),device=device);norms=[]
        order=torch.randperm(len(ty),generator=torch.Generator().manual_seed(config['seed']+epoch)).to(device)
        for idx in order.split(config['batch_size']):
            step+=1;factor=step/warm if step<=warm else (1+math.cos(math.pi*(step-warm)/(total-warm)))/2
            for g in optimizer.param_groups:g['lr']=config['learning_rate']*factor
            optimizer.zero_grad(set_to_none=True)
            first=model(tx[idx]);loss=criterion(first,ty[idx])
            if config.get('rdrop_alpha',0)>0:
                second=model(tx[idx]);loss=0.5*(loss+criterion(second,ty[idx]))
                lp=torch.log_softmax(first,dim=-1);lq=torch.log_softmax(second,dim=-1)
                symmetric=0.5*torch.sum(lp.exp()*(lp-lq)+lq.exp()*(lq-lp),dim=-1).mean()
                loss=loss+config['rdrop_alpha']*symmetric
            loss.backward()
            norms.append(nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True).detach())
            optimizer.step();total_loss+=loss.detach()*len(idx)
            if ema is not None:
                # Warm-start the averaging horizon to avoid a stale random-initialization model.
                decay=min(config['ema_decay'],(1+step)/(10+step))
                with torch.no_grad():
                    for average,current in zip(ema.parameters(),model.parameters()):average.lerp_(current,1-decay)
        evaluation_model=ema if ema is not None else model
        val,_=evaluate(evaluation_model,vx,vy);norm=torch.stack(norms).cpu().numpy()
        history.append(dict(epoch=epoch,train_loss=total_loss.item()/len(ty),
                            **{'val_'+k:v for k,v in val.items() if isinstance(v,float)},
                            grad_mean=float(norm.mean()),grad_max=float(norm.max())))
        save(folder/'history.json',history);key=val['macro_f1'],-val['loss']
        if key>best:
            best=key;bad=0;torch.save(dict(state={n:p.detach().cpu().clone() for n,p in evaluation_model.state_dict().items()},
                config=config,epoch=epoch,vocab_size=len(vocab),fingerprint=fingerprint),folder/'best.pt')
        else:bad+=1
        print(f'{folder.parent.name}/{folder.name} epoch={epoch} F1={val["macro_f1"]:.4f} CE={val["loss"]:.4f}',flush=True)
        if bad>=config['patience']:break
    checkpoint=torch.load(folder/'best.pt',map_location=device,weights_only=True);model.load_state_dict(checkpoint['state'])
    val,logits=evaluate(model,vx,vy);assert abs(val['macro_f1']-best[0])<1e-12
    np.savez_compressed(folder/'predictions.npz',logits=logits,y_true=vy.cpu().numpy(),row_ids=ids)
    result=dict(config=config,validation=val,best_epoch=checkpoint['epoch'],epochs=len(history),
                parameter_count=sum(p.numel() for p in model.parameters()),initial_hash=initial,
                fingerprint=fingerprint,seconds=time.perf_counter()-started,test_evaluated=False,folder=str(folder))
    save(folder/'metrics.json',result);return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['screen','confirm','ablate']);args=parser.parse_args()
    LOCAL.mkdir(exist_ok=True);OUTPUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(candidates=CANDIDATES,base=BASE,screen_seed=42,confirmation_seeds=[42,43,44],
                  screening_rule='Top two full-model validation Macro-F1, tie lower CE',
                  final_rule='Highest three-seed mean full-model validation Macro-F1, tie lower mean CE',
                  ablation_rule='Choose recipe only on full-model score, never on preferred ablation ordering',
                  aspiration_accuracy=0.91,aspiration_macro_f1=0.90,
                  test_policy='No held-out test sample reads or inference',
                  old_test_hashes={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in
                                   ['results_final_test/metrics.json','results_final_test/model_lock.json']})
    if (LOCAL/'protocol.json').exists():assert json.loads((LOCAL/'protocol.json').read_text(encoding='utf-8'))==protocol
    else:save(LOCAL/'protocol.json',protocol)
    if args.phase=='screen':
        results=[]
        for name,changes in CANDIDATES.items():
            results.append(dict(candidate=name,**run({**BASE,**changes,'seed':42},OUTPUT/'screen'/name)))
        ranked=sorted(results,key=lambda r:(-r['validation']['macro_f1'],r['validation']['loss']))
        save(LOCAL/'screen.json',ranked);save(LOCAL/'shortlist.json',[r['candidate'] for r in ranked[:2]])
        print('SHORTLIST',[r['candidate'] for r in ranked[:2]],flush=True)
    elif args.phase=='confirm':
        shortlist=json.loads((LOCAL/'shortlist.json').read_text(encoding='utf-8'));results=[]
        screen=json.loads((LOCAL/'screen.json').read_text(encoding='utf-8'))
        for name in shortlist:
            results.append(next(r for r in screen if r['candidate']==name))
            for seed in [43,44]:results.append(dict(candidate=name,**run({**BASE,**CANDIDATES[name],'seed':seed},OUTPUT/'confirm'/name/f'seed_{seed}')))
        aggregate=[]
        for name in shortlist:
            rows=[r for r in results if r['candidate']==name]
            aggregate.append(dict(candidate=name,macro_f1_mean=float(np.mean([r['validation']['macro_f1'] for r in rows])),
                                  macro_f1_std=float(np.std([r['validation']['macro_f1'] for r in rows],ddof=1)),
                                  accuracy_mean=float(np.mean([r['validation']['accuracy'] for r in rows])),
                                  loss_mean=float(np.mean([r['validation']['loss'] for r in rows]))))
        selected=max(aggregate,key=lambda r:(r['macro_f1_mean'],-r['loss_mean']))['candidate']
        save(LOCAL/'confirmation.json',dict(results=results,aggregate=aggregate,selected=selected))
        print('SELECTED',selected,aggregate,flush=True)
    else:
        confirmation=json.loads((LOCAL/'confirmation.json').read_text(encoding='utf-8'));name=confirmation['selected'];results=[]
        for seed in [42,43,44]:
            for group,change in CHANGES.items():
                if group=='A':r=next(r for r in confirmation['results'] if r['candidate']==name and r['config']['seed']==seed)
                else:r=run({**BASE,**CANDIDATES[name],**change,'seed':seed},OUTPUT/'ablation'/f'seed_{seed}'/group)
                results.append(dict(group=group,**r))
        save(LOCAL/'ablation.json',results);print('ABLATION COMPLETE',flush=True)
    for n,h in protocol['old_test_hashes'].items():assert hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h


if __name__=='__main__':main()
