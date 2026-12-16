"""Behavior checks, independent head reference, genuine switches and fair init."""
import math
import torch
from torch import nn
from model import Attention,Classifier
from train import DEFAULT,CHANGES


def main():
    attention=Attention(8,2,0).double().eval()
    x=torch.randn(2,4,8,dtype=torch.float64);valid=torch.tensor([[1,1,0,0],[1,1,1,0]],dtype=torch.bool)
    heads=[]
    for h in range(2):
        q,k,v=[layer(x)[...,h*4:(h+1)*4] for layer in [attention.query,attention.key,attention.value]]
        score=(q@k.transpose(-1,-2))/2
        weights=score.masked_fill(~valid[:,None,:],float('-inf')).softmax(-1)
        heads.append(weights@v)
    torch.testing.assert_close(attention(x,valid),attention.output(torch.cat(heads,-1)))
    initial=[]
    for group,change in CHANGES.items():
        c={**DEFAULT,**change};m=Classifier(80,c).eval();initial.append(m.shared_initial_hash())
        a=torch.tensor([[2,3,4]]);b=torch.tensor([[2,3,4,0,0]])
        torch.testing.assert_close(m(a),m(b),atol=1e-6,rtol=1e-4)
        if group=='E':torch.testing.assert_close(m(b),m(torch.tensor([[4,2,3,0,0]])),atol=1e-6,rtol=1e-4)
        if group=='G':assert all(not block.residual for block in m.blocks)
        if group=='H':assert not any(isinstance(layer,nn.LayerNorm) for layer in m.modules())
        if group=='F':assert all(block.attention.heads==1 for block in m.blocks)
        loss=nn.CrossEntropyLoss()(m(b),torch.tensor([1]));loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    assert len(set(initial))==1
    print('PASS: independent attention reference, padding, no-position permutation, switches, gradients, same shared initialization')


if __name__=='__main__':main()
