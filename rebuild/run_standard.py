"""Two registered depths; full-model-only selection, then eight paired conditions."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from datetime import datetime,timedelta,timezone
import hashlib,json,math,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from data import ROOT,load
from train import seed_all,scores,save,CHANGES
from standard_baseline import StandardClassifier

LOCAL=ROOT/'rebuild/standard_results'
LARGE=Path('D:/CodexTaskCache/lab3-standard-20261217')
BASE=dict(width=128,heads=4,ff_width=512,layers=2,dropout=0.1,
          positional=True,residual=True,normalization=True,learning_rate=0.0005,
          optimizer='Adam',weight_decay=0.0,label_smoothing=0.1,
          batch_size=128,max_len=40,max_epochs=30,patience=5,seed=42)
# Relative to the chosen A recipe: two optimizer strategies, dropout and smoothing controls.
ABLATIONS={'A':{},'B':{'optimizer':'AdamW','weight_decay':0.01},
           'C':{'dropout':0.0},'D':{'label_smoothing':0.0},
           'E':{'positional':False},'F':{'heads':1},'G':{'residual':False},'H':{'normalization':False}}


@torch.inference_mode()
def evaluate(model,x,y):
    model.eval();logits=torch.cat([model(b) for b in x.split(128)])
    return {**scores(y.cpu().numpy(),logits.argmax(-1).cpu().numpy()),
            'loss':nn.CrossEntropyLoss()(logits,y).item()},logits.cpu().numpy()


def run(config,folder,tensors,vocab,metadata):
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'metrics.json').exists():
        prior=json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
        assert prior['config']==config and prior['fingerprint']==metadata['fingerprint'];return prior
    seed_all(config['seed']);model=StandardClassifier(len(vocab),config).cuda()
    shared=model.shared_hash();initial_scale=float((model.embedding.weight[1:]*math.sqrt(config['width'])).square().mean().sqrt())
    optimizer=(torch.optim.Adam if config['optimizer']=='Adam' else torch.optim.AdamW)(
        model.parameters(),lr=config['learning_rate'],betas=(0.9,0.98),eps=1e-9,weight_decay=config['weight_decay'])
    criterion=nn.CrossEntropyLoss(label_smoothing=config['label_smoothing'])
    tx,ty,vx,vy=tensors;warmup=2*math.ceil(len(ty)/config['batch_size'])
    best=(-float('inf'),-float('inf'));bad=step=0;history=[];started=time.perf_counter()
    save(folder/'config.json',config)
    for epoch in range(1,config['max_epochs']+1):
        model.train();total=torch.zeros((),device='cuda');norms=[]
        order=torch.randperm(len(ty),generator=torch.Generator().manual_seed(config['seed']+epoch)).cuda()
        for idx in order.split(config['batch_size']):
            step+=1;factor=min(step/warmup,math.sqrt(warmup/step))
            for group in optimizer.param_groups:group['lr']=config['learning_rate']*factor
            optimizer.zero_grad(set_to_none=True);loss=criterion(model(tx[idx]),ty[idx]);loss.backward()
            norms.append(nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True).detach())
            optimizer.step();total+=loss.detach()*len(idx)
        val,_=evaluate(model,vx,vy);norm=torch.stack(norms).cpu().numpy()
        history.append(dict(epoch=epoch,train_objective=total.item()/len(ty),
                            **{'val_'+k:v for k,v in val.items() if isinstance(v,float)},
                            preclip_gradient_mean=float(norm.mean()),preclip_gradient_max=float(norm.max()),
                            clipped_fraction=float(np.mean(norm>1))))
        save(folder/'history.json',history);key=val['macro_f1'],-val['loss']
        if key>best:
            best=key;bad=0;torch.save(dict(state={n:p.detach().cpu().clone() for n,p in model.state_dict().items()},
                config=config,epoch=epoch,vocab_size=len(vocab),fingerprint=metadata['fingerprint']),folder/'best.pt')
        else:bad+=1
        print(f"{folder.parent.name}/{folder.name} e={epoch} F1={val['macro_f1']:.4f} CE={val['loss']:.4f}",flush=True)
        if bad>=config['patience']:break
    checkpoint=torch.load(folder/'best.pt',map_location='cuda',weights_only=True);model.load_state_dict(checkpoint['state'])
    val,logits=evaluate(model,vx,vy);assert abs(val['macro_f1']-best[0])<1e-12
    np.savez_compressed(folder/'predictions.npz',logits=logits,y_true=vy.cpu().numpy(),row_ids=metadata['val_row_ids'])
    result=dict(config=config,validation=val,best_epoch=checkpoint['epoch'],epochs=len(history),
                updates=step,parameter_count=sum(p.numel() for p in model.parameters()),
                shared_initial_hash=shared,initial_embedding_rms=initial_scale,
                fingerprint=metadata['fingerprint'],seconds=time.perf_counter()-started,test_evaluated=False,folder=str(folder))
    save(folder/'metrics.json',result);return result


def main():
    LOCAL.mkdir(exist_ok=True);LARGE.mkdir(parents=True,exist_ok=True)
    protocol=dict(created_at_local=datetime.now(timezone(timedelta(hours=8))).isoformat(),base=BASE,
        depths=[2,6],training_seeds=[42,43,44],ablations=ABLATIONS,
        reference='https://arxiv.org/html/1706.03762v7',
        scope='Classifier adaptation of original encoder, not WMT numerical reproduction',
        differences='d_model128 not512; 4heads not8; 2/6 layers; CLS classification not translation; '
                    'peak LR0.0005 with 150-step warmup and inverse-sqrt decay; max30 epochs with patience5',
        embedding_initialization='Normal std=1/sqrt(width), then multiply by sqrt(width); position PE RMS=1/sqrt(2)',
        selection='Choose depth using full-model three-seed mean validation Macro-F1, tie lower mean ordinary CE; ablations do not choose recipe',
        test_policy='No test samples read or test inference',old_test_hashes={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in
            ['results_final_test/metrics.json','results_final_test/model_lock.json']})
    path=LOCAL/'protocol.json'
    if path.exists():
        old=json.loads(path.read_text(encoding='utf-8'));assert {k:v for k,v in old.items() if k!='created_at_local'}=={k:v for k,v in protocol.items() if k!='created_at_local'}
    else:save(path,protocol)
    torch.set_num_threads(4);arrays,vocab,metadata=load(LOCAL)
    tensors=tuple(torch.from_numpy(a).cuda() for p in ['train','val'] for a in arrays[p])
    screen=[]
    for depth in [2,6]:
        for seed in [42,43,44]:screen.append(run({**BASE,'layers':depth,'seed':seed},LARGE/'depth'/f'layers_{depth}'/f'seed_{seed}',tensors,vocab,metadata))
    aggregate=[]
    for depth in [2,6]:
        part=[r for r in screen if r['config']['layers']==depth]
        aggregate.append(dict(depth=depth,macro_f1_mean=float(np.mean([r['validation']['macro_f1'] for r in part])),
                              macro_f1_std=float(np.std([r['validation']['macro_f1'] for r in part],ddof=1)),
                              loss_mean=float(np.mean([r['validation']['loss'] for r in part]))))
    depth=max(aggregate,key=lambda r:(r['macro_f1_mean'],-r['loss_mean']))['depth']
    save(LOCAL/'depth_selection.json',dict(results=screen,aggregate=aggregate,selected_depth=depth))
    print('DEPTH SELECTED',depth,aggregate,flush=True)
    results=[]
    for seed in [42,43,44]:
        for group,changes in ABLATIONS.items():
            if group=='A':result=next(r for r in screen if r['config']['seed']==seed and r['config']['layers']==depth)
            else:result=run({**BASE,'layers':depth,'seed':seed,**changes},LARGE/'ablations'/f'seed_{seed}'/group,tensors,vocab,metadata)
            results.append(dict(group=group,**result))
    save(LOCAL/'all_results.json',results)
    for name,h in protocol['old_test_hashes'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h
    print('COMPLETE: 6 baseline runs and 21 new ablations',flush=True)


if __name__=='__main__':main()
