"""Handwritten Transformer encoder for the waimai sentiment experiment."""

import math

import torch
from torch import nn


class SinusoidalPositionEncoding(nn.Module):
    def __init__(self, d_model, max_len):
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        frequency = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        encoding = torch.zeros(max_len, d_model)
        encoding[:, 0::2] = torch.sin(position * frequency)
        encoding[:, 1::2] = torch.cos(position * frequency)
        self.register_buffer("encoding", encoding.unsqueeze(0))

    def forward(self, x):
        return x + self.encoding[:, : x.size(1)]


class MultiHeadSelfAttention(nn.Module):
    """Explicit Q/K/V projections, head split, scaled scores and head merge."""

    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attention_dropout = nn.Dropout(dropout)

    def forward(self, x, valid_mask):
        batch, length, width = x.shape

        def split_heads(projection):
            return projection(x).reshape(
                batch, length, self.n_heads, self.head_dim
            ).transpose(1, 2)

        q = split_heads(self.q_proj)
        k = split_heads(self.k_proj)
        v = split_heads(self.v_proj)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # Every query may attend only to real keys. This is bidirectional attention.
        scores = scores.masked_fill(~valid_mask[:, None, None, :], float("-inf"))
        weights = self.attention_dropout(torch.softmax(scores, dim=-1))
        context = torch.matmul(weights, v)
        context = context.transpose(1, 2).contiguous().reshape(batch, length, width)
        return self.out_proj(context)


class EncoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout, residual=True, layernorm=True):
        super().__init__()
        self.attention = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model) if layernorm else nn.Identity()
        self.norm2 = nn.LayerNorm(d_model) if layernorm else nn.Identity()
        self.attention_output_dropout = nn.Dropout(dropout)
        self.ffn_output_dropout = nn.Dropout(dropout)
        self.residual = residual

    def forward(self, x, valid_mask):
        attended = self.attention_output_dropout(self.attention(x, valid_mask))
        x = self.norm1(x + attended if self.residual else attended)
        transformed = self.ffn_output_dropout(self.ffn(x))
        return self.norm2(x + transformed if self.residual else transformed)


class SentimentTransformer(nn.Module):
    def __init__(self, vocab_size, max_len=40, d_model=128, n_heads=4,
                 d_ff=256, n_layers=2, dropout=0.2, positional=True,
                 residual=True, layernorm=True, **unused):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.position = (
            SinusoidalPositionEncoding(d_model, max_len) if positional else nn.Identity()
        )
        self.embedding_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            EncoderBlock(d_model, n_heads, d_ff, dropout, residual, layernorm)
            for _ in range(n_layers)
        ])
        self.classifier_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, 2)
        self.reset_parameters()

    def reset_parameters(self):
        # Keep initialization comparable across configurations with/without norms.
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                with torch.no_grad():
                    module.weight[0].zero_()

    def forward(self, token_ids):
        valid = token_ids.ne(0)
        x = self.embedding(token_ids) * math.sqrt(self.d_model)
        x = self.embedding_dropout(self.position(x))
        for block in self.blocks:
            x = block(x, valid)
        # PAD queries cannot contribute to the sentence representation.
        mask = valid.unsqueeze(-1).to(x.dtype)
        pooled = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return self.classifier(self.classifier_dropout(pooled))

