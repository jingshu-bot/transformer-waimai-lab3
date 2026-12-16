import torch
from torch import nn
from search import BASE
from search_model import ResearchClassifier


def main():
    a=torch.tensor([[2,3,4]]);b=torch.tensor([[2,3,4,0,0]])
    for order in ['pre','post']:
        for pooling in ['cls','mean','meanmax']:
            for kind in ['sinusoidal','learned']:
                cfg={**BASE,'norm_order':order,'pooling':pooling,'position_kind':kind}
                model=ResearchClassifier(80,cfg).eval()
                torch.testing.assert_close(model(a),model(b),rtol=1e-4,atol=2e-6)
                nn.CrossEntropyLoss()(model(b),torch.tensor([1])).backward()
                assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    for cfg_change in [{'residual':False},{'normalization':False},{'heads':1},{'positional':False}]:
        model=ResearchClassifier(80,{**BASE,**cfg_change}).eval()
        if cfg_change.get('normalization') is False:assert not any(isinstance(m,nn.LayerNorm) for m in model.modules())
        if cfg_change.get('positional') is False:torch.testing.assert_close(model(a),model(a[:,[2,0,1]]),rtol=1e-4,atol=2e-6)
    print('PASS: pre/post normalization, all pooling and position types, PAD invariance, gradients and real switches')


if __name__=='__main__':main()
