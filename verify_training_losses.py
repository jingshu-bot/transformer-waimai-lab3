"""Check soft targets and the ordinary CE used for every validation comparison."""

import torch
from torch import nn

from run_experiments import evaluate, make_loss_functions


def main():
    torch.manual_seed(42)
    logits = torch.tensor([[0.4, 1.2], [1.5, -0.3], [-0.4, 0.7]], requires_grad=True)
    labels = torch.tensor([1, 0, 0])
    expected_ce = nn.CrossEntropyLoss()(logits, labels)
    for smoothing in [0.0, 0.05, 0.1]:
        train_loss, val_loss = make_loss_functions(smoothing)
        targets = (1 - smoothing) * nn.functional.one_hot(labels, 2) + smoothing / 2
        expected_training = -(targets * logits.log_softmax(-1)).sum(-1).mean()
        torch.testing.assert_close(train_loss(logits, labels), expected_training)
        torch.testing.assert_close(val_loss(logits, labels), expected_ce)
        assert val_loss.label_smoothing == 0
        observed, predicted, probabilities = evaluate(nn.Identity(), logits.detach(), labels, 2, val_loss)
        assert abs(observed["loss"] - expected_ce.item()) < 1e-6
        assert predicted.tolist() == logits.argmax(-1).tolist()
        assert len(probabilities) == len(labels)
        gradient = torch.autograd.grad(train_loss(logits, labels), logits, retain_graph=True)[0]
        assert torch.isfinite(gradient).all()
    print("PASS: smoothed targets, finite gradients, ordinary validation CE and batched evaluation")


if __name__ == "__main__":
    main()
