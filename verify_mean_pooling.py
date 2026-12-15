"""Verify actual control architecture, PAD/order invariance and matched initialization."""

import torch
from torch import nn

from mean_pooling_baseline import MeanPoolingBaseline
from model import EncoderBlock, MultiHeadSelfAttention, SentimentTransformer
from run_experiments import seed_everything


def main():
    seed_everything(42)
    reference = SentimentTransformer(100)
    seed_everything(42)
    baseline = MeanPoolingBaseline(100).eval()
    torch.testing.assert_close(reference.embedding.weight, baseline.embedding.weight, rtol=0, atol=0)
    torch.testing.assert_close(reference.classifier.weight, baseline.classifier.weight, rtol=0, atol=0)
    torch.testing.assert_close(reference.classifier.bias, baseline.classifier.bias, rtol=0, atol=0)
    assert not any(isinstance(m, (EncoderBlock, MultiHeadSelfAttention, nn.LayerNorm))
                   for m in baseline.modules())
    assert sum(isinstance(m, nn.Linear) for m in baseline.modules()) == 1
    short = torch.tensor([[2, 3, 4]])
    padded = torch.tensor([[2, 3, 4, 0, 0]])
    permuted = torch.tensor([[4, 2, 3, 0, 0]])
    torch.testing.assert_close(baseline(short), baseline(padded))
    torch.testing.assert_close(baseline(padded), baseline(permuted))
    nn.CrossEntropyLoss()(baseline(padded), torch.tensor([1])).backward()
    assert torch.count_nonzero(baseline.embedding.weight.grad[0]) == 0
    assert all(torch.isfinite(p.grad).all() for p in baseline.parameters() if p.grad is not None)
    print("PASS: shared initial embedding/head, no encoder, PAD/order invariance and finite gradients")


if __name__ == "__main__":
    main()
