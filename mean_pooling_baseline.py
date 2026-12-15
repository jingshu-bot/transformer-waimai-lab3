"""Order-invariant embedding/mean/linear control with matched shared weights."""

import math

import torch
from torch import nn

from model import SentimentTransformer
from run_experiments import common_initialization_hash


class MeanPoolingBaseline(nn.Module):
    def __init__(self, vocab_size, d_model=128, dropout=0.2, **config):
        super().__init__()
        # This reference is freshly randomly initialized, never a trained checkpoint.
        # Its common initial weights match A under the same seed.
        reference = SentimentTransformer(vocab_size, d_model=d_model, dropout=dropout, **config)
        reference_hash = common_initialization_hash(reference)
        self.d_model = d_model
        # Avoid changing the RNG state merely to allocate the control's layers.
        with torch.random.fork_rng(devices=[]):
            self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
            self.embedding_dropout = nn.Dropout(dropout)
            self.classifier_dropout = nn.Dropout(dropout)
            self.classifier = nn.Linear(d_model, 2)
        self.embedding.load_state_dict(reference.embedding.state_dict())
        self.classifier.load_state_dict(reference.classifier.state_dict())
        self.initialization_info = {
            "method": "Shared embedding and classifier copied from a fresh random A initialization",
            "reference_common_parameter_sha256": reference_hash,
            "trained_reference_weights_used": False,
        }

    def forward(self, token_ids):
        mask = token_ids.ne(0).unsqueeze(-1)
        x = self.embedding_dropout(self.embedding(token_ids) * math.sqrt(self.d_model))
        pooled = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return self.classifier(self.classifier_dropout(pooled))
