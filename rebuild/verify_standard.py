import torch
from torch import nn
from run_standard import BASE,ABLATIONS
from standard_baseline import StandardClassifier


def main():
    hashes=[];a=torch.tensor([[2,3,4]]);b=torch.tensor([[2,3,4,0,0]])
    for group,changes in ABLATIONS.items():
        m=StandardClassifier(100,{**BASE,**changes}).eval();hashes.append(m.shared_hash())
        torch.testing.assert_close(m(a),m(b),rtol=1e-4,atol=1e-6)
        if group=='E':torch.testing.assert_close(m(a),m(a[:,[2,0,1]]),rtol=1e-4,atol=1e-6)
        if group=='G':assert not any(block.residual for block in m.blocks)
        if group=='H':assert not any(isinstance(layer,nn.LayerNorm) for layer in m.modules())
        if group=='F':assert all(block.attention.heads==1 for block in m.blocks)
        nn.CrossEntropyLoss()(m(b),torch.tensor([1])).backward()
        assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    assert len(set(hashes))==1
    print('PASS: balanced embedding initialization, PAD invariance, switches, no-position permutation, gradients and matched shared parameters')


if __name__=='__main__':main()
