"""New controlled study: independent model/trainer; fixed budget, seeds, selection."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch
from torch import nn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

from data import ROOT, load
from model import Classifier

DEFAULT = dict(width=128, heads=4, ff_width=256, layers=4, dropout=0.1,
               positional=True, position_scale=0.1, residual=True, normalization=True,
               optimizer="AdamW", weight_decay=0.01, learning_rate=0.0003,
               label_smoothing=0.1, batch_size=128, max_len=40,
               max_epochs=30, patience=5, warmup_fraction=0.05, gradient_clip=1.0, seed=42)
CHANGES = {"A": {}, "B": {"optimizer": "Adam"}, "C": {"dropout": 0.0},
           "D": {"weight_decay": 0.0}, "E": {"positional": False},
           "F": {"heads": 1}, "G": {"residual": False}, "H": {"normalization": False}}


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def scores(y, pred):
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    macro = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)[2]
    return dict(accuracy=float(accuracy_score(y, pred)), precision=float(p), recall=float(r),
                f1=float(f), macro_f1=float(macro), confusion_matrix=confusion_matrix(y, pred, labels=[0,1]).tolist())


@torch.inference_mode()
def evaluate(model, x, y):
    model.eval()
    logits = torch.cat([model(batch) for batch in x.split(128)])
    loss = nn.CrossEntropyLoss()(logits, y).item()
    pred = logits.argmax(-1).cpu().numpy()
    return {**scores(y.cpu().numpy(), pred), "loss": loss}, logits.cpu().numpy()


def run(config, directory, tensors, metadata, vocab):
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "metrics.json").exists():
        old = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        assert old["config"] == config and old["fingerprint"] == metadata["fingerprint"]
        return old
    seed_all(config["seed"])
    device = tensors[0].device
    model = Classifier(len(vocab), config).to(device)
    initial_hash = model.shared_initial_hash()
    cls = torch.optim.AdamW if config["optimizer"] == "AdamW" else torch.optim.Adam
    optimizer = cls(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    criterion = nn.CrossEntropyLoss(label_smoothing=config["label_smoothing"])
    train_x, train_y, val_x, val_y = tensors
    steps = math.ceil(len(train_y) / config["batch_size"])
    total_steps = steps * config["max_epochs"]
    warmup = max(1, int(total_steps * config["warmup_fraction"]))
    history, best, bad_epochs, step = [], (-float("inf"), -float("inf")), 0, 0
    started = time.perf_counter()
    save(directory / "config.json", config)
    for epoch in range(1, config["max_epochs"] + 1):
        t = time.perf_counter(); model.train()
        order = torch.randperm(len(train_y), generator=torch.Generator().manual_seed(config["seed"]+epoch)).to(device)
        loss_sum = torch.zeros((), device=device); norms=[]
        for index in order.split(config["batch_size"]):
            step += 1
            factor = step / warmup if step <= warmup else 0.5*(1+math.cos(math.pi*(step-warmup)/(total_steps-warmup)))
            for param_group in optimizer.param_groups: param_group["lr"] = config["learning_rate"] * factor
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(train_x[index]), train_y[index]); loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"], error_if_nonfinite=True)
            norms.append(norm.detach()); optimizer.step(); loss_sum += loss.detach()*len(index)
        validation, _ = evaluate(model, val_x, val_y)
        norms = torch.stack(norms).cpu().numpy()
        record = dict(epoch=epoch, train_objective=loss_sum.item()/len(train_y),
                      **{"val_"+k:v for k,v in validation.items() if isinstance(v,float)},
                      gradient_norm_mean=float(norms.mean()), gradient_norm_max=float(norms.max()),
                      clipped_fraction=float(np.mean(norms>config["gradient_clip"])), seconds=time.perf_counter()-t)
        history.append(record); save(directory / "history.json", history)
        key = (validation["macro_f1"], -validation["loss"])
        if key > best:
            best=key; bad_epochs=0
            torch.save(dict(state={n:p.detach().cpu().clone() for n,p in model.state_dict().items()},
                            config=config, epoch=epoch, validation=validation,
                            vocab_size=len(vocab), fingerprint=metadata["fingerprint"]), directory/"best.pt")
        else: bad_epochs += 1
        print(f"{directory.parent.name}/{directory.name} epoch={epoch} val_f1={validation['macro_f1']:.4f} "
              f"val_loss={validation['loss']:.4f} grad={norms.mean():.3f}",flush=True)
        if bad_epochs >= config["patience"]: break
    checkpoint=torch.load(directory/"best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state"])
    validation, logits = evaluate(model, val_x, val_y)
    assert abs(validation["macro_f1"]-best[0])<1e-12
    np.savez_compressed(directory/"validation_predictions.npz",logits=logits,
                        y_true=val_y.cpu().numpy(),source_row_id=metadata["val_row_ids"])
    result=dict(config=config,validation=validation,best_epoch=checkpoint["epoch"],
                epochs_completed=len(history), updates=step, parameter_count=sum(p.numel() for p in model.parameters()),
                shared_initial_hash=initial_hash, fingerprint=metadata["fingerprint"],
                training_seconds=time.perf_counter()-started,test_evaluated=False)
    save(directory/"metrics.json", result)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--groups',nargs='+',default=list(CHANGES),choices=list(CHANGES))
    parser.add_argument('--seeds',nargs='+',type=int,default=[42,43,44])
    args=parser.parse_args()
    output=ROOT/'rebuild/results';output.mkdir(parents=True,exist_ok=True)
    protocol=dict(defaults=DEFAULT,changes=CHANGES,selection='Highest natural validation Macro-F1; tie lower ordinary CE',
                  stopping='patience 5 without lexicographic validation improvement; max 30 epochs',
                  test_policy='No original held-out test reads or inference',
                  seeds=[42,43,44],new_model='Four-layer post-norm Transformer with trainable CLS token')
    if (output/'protocol.json').exists():assert json.loads((output/'protocol.json').read_text(encoding='utf-8'))==protocol
    else:save(output/'protocol.json',protocol)
    arrays,vocab,metadata=load(output)
    torch.set_num_threads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tensors=tuple(torch.from_numpy(a).to(device) for part in ['train','val'] for a in arrays[part])
    save(output/'environment.json',dict(torch=torch.__version__,device=str(device),
         gpu=torch.cuda.get_device_name() if device.type=='cuda' else None,
         source_hashes={n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest() for n in ['model.py','data.py','train.py']}))
    for seed in args.seeds:
        for group in args.groups:
            config={**DEFAULT,**CHANGES[group],'seed':seed}
            run(config,output/f'seed_{seed}'/group,tensors,metadata,vocab)
    print('COMPLETE',flush=True)


if __name__=='__main__':main()
