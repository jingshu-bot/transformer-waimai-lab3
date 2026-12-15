"""Behavioral checks for masks, attention math, ablations and gradients."""

import math

import torch
from torch import nn

from model import MultiHeadSelfAttention, SentimentTransformer, SinusoidalPositionEncoding


def main():
    torch.manual_seed(42)
    attention = MultiHeadSelfAttention(8, 2, 0.0).double().eval()
    x = torch.randn(2, 4, 8, dtype=torch.float64)
    mask = torch.tensor([[True, True, False, False], [True, True, True, False]])
    heads = []
    for head in range(2):
        section = slice(head * 4, (head + 1) * 4)
        q = attention.q_proj(x)[..., section]
        k = attention.k_proj(x)[..., section]
        v = attention.v_proj(x)[..., section]
        score = (q @ k.transpose(-2, -1)) / math.sqrt(4)
        score = score.masked_fill(~mask[:, None, :], float("-inf"))
        heads.append(torch.softmax(score, dim=-1) @ v)
    expected = attention.out_proj(torch.cat(heads, dim=-1))
    torch.testing.assert_close(attention(x, mask), expected)

    encoding = SinusoidalPositionEncoding(8, 40)
    torch.testing.assert_close(encoding.encoding[0, 0, 0::2], torch.zeros(4))
    torch.testing.assert_close(encoding.encoding[0, 0, 1::2], torch.ones(4))

    for change in ({}, {"positional": False}, {"n_heads": 1},
                   {"residual": False}, {"layernorm": False}, {"dropout": 0.0}):
        model = SentimentTransformer(100, **change).eval()
        short = torch.tensor([[2, 3, 4]])
        padded = torch.tensor([[2, 3, 4, 0, 0, 0, 0]])
        torch.testing.assert_close(model(short), model(padded), rtol=1e-4, atol=1e-6)
        before = model(padded).detach()
        with torch.no_grad():
            model.embedding.weight[0].fill_(100.0)
        torch.testing.assert_close(before, model(padded), rtol=1e-4, atol=1e-6)
        logits = model(torch.tensor([[2, 3, 0], [4, 5, 6]]))
        nn.CrossEntropyLoss()(logits, torch.tensor([0, 1])).backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        if not change.get("layernorm", True):
            assert not any(isinstance(m, nn.LayerNorm) for m in model.modules())
        if change.get("dropout") == 0.0:
            assert all(m.p == 0 for m in model.modules() if isinstance(m, nn.Dropout))
    print("PASS: attention reference, sinusoidal positions, PAD invariance, ablations, gradients")


if __name__ == "__main__":
    main()
