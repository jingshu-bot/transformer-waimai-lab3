"""Full Transformer with controlled positional amplitude and learned pooling."""

import math

import torch
from torch import nn

from model import SentimentTransformer
from run_experiments import common_initialization_hash


class ImprovedSentimentTransformer(SentimentTransformer):
    def __init__(self, vocab_size, position_scale=1.0, pooling="mean", lexical_fusion=False, **config):
        if position_scale <= 0:
            raise ValueError("Position scale must remain positive")
        if pooling not in ["mean", "attention", "max"]:
            raise ValueError("Unknown pooling method")
        super().__init__(vocab_size, **config)
        self.position_scale = float(position_scale)
        self.pooling = pooling
        self.lexical_fusion = lexical_fusion
        reference_hash = common_initialization_hash(self)
        if pooling == "attention":
            # Starting at uniform weights keeps the initial sentence representation
            # matched to mean pooling while allowing token importance to be learned.
            with torch.random.fork_rng(devices=[]):
                self.pool_score = nn.Linear(self.d_model, 1, bias=False)
            nn.init.zeros_(self.pool_score.weight)
        if lexical_fusion:
            with torch.random.fork_rng(devices=[]):
                self.lexical_classifier = nn.Linear(self.d_model, 2)
            self.lexical_classifier.load_state_dict(self.classifier.state_dict())
            self.fusion_logit = nn.Parameter(torch.zeros(()))
        self.initialization_info = {
            "reference_common_parameter_sha256": reference_hash,
            "shared_parameters": "All original Transformer parameters use the same random initialization",
            "attention_pooling_initialization": "Uniform over non-PAD tokens" if pooling == "attention" else None,
            "lexical_fusion": lexical_fusion,
        }

    def pool_features(self, features, valid):
        if self.pooling == "max":
            return features.masked_fill(~valid.unsqueeze(-1), float("-inf")).max(dim=1).values, None
        if self.pooling == "attention":
            score = self.pool_score(features).squeeze(-1)
            score = score.masked_fill(~valid, float("-inf"))
            weights = torch.softmax(score, dim=1)
            return torch.sum(features * weights.unsqueeze(-1), dim=1), weights
        weights = valid.to(features.dtype) / valid.sum(dim=1, keepdim=True).clamp_min(1)
        return torch.sum(features * weights.unsqueeze(-1), dim=1), weights

    def forward(self, token_ids):
        valid = token_ids.ne(0)
        lexical = self.embedding(token_ids) * math.sqrt(self.d_model)
        x = lexical
        x = x + self.position_scale * self.position.encoding[:, :x.size(1)]
        x = self.embedding_dropout(x)
        for block in self.blocks:
            x = block(x, valid)
        pooled, _ = self.pool_features(x, valid)
        contextual_logits = self.classifier(self.classifier_dropout(pooled))
        if self.lexical_fusion:
            mask = valid.unsqueeze(-1)
            lexical_mean = (lexical * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            lexical_logits = self.lexical_classifier(self.classifier_dropout(lexical_mean))
            gate = torch.sigmoid(self.fusion_logit)
            return gate * contextual_logits + (1 - gate) * lexical_logits
        return contextual_logits
