"""Verify matched initial outputs, attention pooling masks and retained encoder."""

import torch
from torch import nn

from improved_model import ImprovedSentimentTransformer
from model import SentimentTransformer
from run_experiments import seed_everything
from run_improvement_study import ImprovedConfig, loss_functions


def main():
    tokens = torch.tensor([[2, 3, 4, 0, 0], [4, 5, 0, 0, 0]])
    seed_everything(42)
    reference = SentimentTransformer(100).eval()
    seed_everything(42)
    improved = ImprovedSentimentTransformer(100, pooling="attention").eval()
    torch.testing.assert_close(reference(tokens), improved(tokens), rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(improved(tokens[:, :3]), improved(tokens), rtol=1e-4, atol=1e-6)
    features = torch.randn(2, 5, 128)
    valid = tokens.ne(0)
    _, weights = improved.pool_features(features, valid)
    assert torch.all(weights[~valid] == 0)
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(2))
    with torch.no_grad():
        improved.pool_score.weight[0, 0] = 0.5
    changed = features.clone()
    changed[~valid] = 100000
    torch.testing.assert_close(improved.pool_features(features, valid)[0],
                               improved.pool_features(changed, valid)[0])
    loss = nn.CrossEntropyLoss()(improved(tokens), torch.tensor([0, 1]))
    loss.backward()
    assert improved.pool_score.weight.grad.abs().sum() > 0
    assert all(torch.isfinite(p.grad).all() for p in improved.parameters() if p.grad is not None)
    assert len(improved.blocks) == 2 and all(b.residual for b in improved.blocks)
    assert all(isinstance(b.norm1, nn.LayerNorm) and isinstance(b.norm2, nn.LayerNorm)
               for b in improved.blocks)
    weighted_train, ordinary_val = loss_functions(ImprovedConfig(positive_class_weight=1.5), torch.device("cpu"))
    assert weighted_train.weight.tolist() == [1.0, 1.5]
    assert ordinary_val.weight is None and ordinary_val.label_smoothing == 0
    for pooling, fusion in [("max", False), ("attention", True)]:
        seed_everything(42)
        variant = ImprovedSentimentTransformer(100, position_scale=0.1, pooling=pooling,
                                              lexical_fusion=fusion).eval()
        torch.testing.assert_close(variant(tokens[:, :3]), variant(tokens), rtol=1e-4, atol=1e-6)
        nn.CrossEntropyLoss()(variant(tokens), torch.tensor([0, 1])).backward()
        assert all(torch.isfinite(p.grad).all() for p in variant.parameters() if p.grad is not None)
        if fusion:
            assert variant.fusion_logit.grad is not None
            assert variant.lexical_classifier.weight.grad.abs().sum() > 0
    print("PASS: initial output equivalence, PAD-safe learned pooling, gradients and full encoder; ordinary validation CE")


if __name__ == "__main__":
    main()
