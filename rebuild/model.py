"""Independent, explicit Transformer classifier. No high-level attention APIs."""
import hashlib
import math
import torch
from torch import nn


class Attention(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.heads, self.dim = heads, width // heads
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.output = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, valid):
        b, length, width = x.shape
        q, k, v = [layer(x).view(b, length, self.heads, self.dim).transpose(1, 2)
                   for layer in [self.query, self.key, self.value]]
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.dim)
        scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))
        weights = scores.softmax(dim=-1)
        context = self.dropout(weights) @ v
        merged = context.transpose(1, 2).contiguous().view(b, length, width)
        return self.output(merged)


class Block(nn.Module):
    def __init__(self, width, heads, ff_width, dropout, residual, normalization):
        super().__init__()
        self.residual = residual
        self.attention = Attention(width, heads, dropout)
        self.ff = nn.Sequential(nn.Linear(width, ff_width), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(ff_width, width))
        self.attention_drop = nn.Dropout(dropout)
        self.ff_drop = nn.Dropout(dropout)
        self.norm_attention = nn.LayerNorm(width) if normalization else nn.Identity()
        self.norm_ff = nn.LayerNorm(width) if normalization else nn.Identity()

    def forward(self, x, valid):
        update = self.attention_drop(self.attention(x, valid))
        x = self.norm_attention(x + update if self.residual else update)
        update = self.ff_drop(self.ff(x))
        return self.norm_ff(x + update if self.residual else update)


class Classifier(nn.Module):
    def __init__(self, vocab_size, config):
        super().__init__()
        self.config = dict(config)
        width = config["width"]
        if width % 2:
            raise ValueError("width must be even")
        self.embedding = nn.Embedding(vocab_size, width, padding_idx=0)
        self.cls = nn.Parameter(torch.empty(1, 1, width))
        length = config["max_len"] + 1
        position = torch.arange(length).float()[:, None]
        frequency = torch.exp(torch.arange(0, width, 2).float() * (-math.log(10000) / width))
        pe = torch.zeros(length, width)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(position * frequency), torch.cos(position * frequency)
        self.register_buffer("position", pe[None])
        self.input_drop = nn.Dropout(config["dropout"])
        self.blocks = nn.ModuleList([
            Block(width, config["heads"], config["ff_width"], config["dropout"],
                  config["residual"], config["normalization"]) for _ in range(config["layers"])
        ])
        self.output_drop = nn.Dropout(config["dropout"])
        self.head = nn.Linear(width, 2)
        self.initialize(config["seed"])

    def initialize(self, seed):
        # Each parameter name has its own generator. Removing norms cannot shift
        # initialization of downstream shared weights.
        for name, parameter in self.named_parameters():
            offset = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")
            generator = torch.Generator().manual_seed(seed + offset)
            with torch.no_grad():
                if name.endswith("bias"):
                    parameter.zero_()
                elif "norm_" in name and name.endswith("weight"):
                    parameter.fill_(1.0)
                elif name in ["cls", "embedding.weight"]:
                    parameter.normal_(0, 0.02, generator=generator)
                else:
                    nn.init.xavier_uniform_(parameter, generator=generator)
        with torch.no_grad():
            self.embedding.weight[0].zero_()

    def forward(self, ids):
        if ids.size(1) > self.config["max_len"]:
            raise ValueError("Input exceeds maximum sequence length")
        valid = torch.cat([torch.ones(len(ids), 1, dtype=torch.bool, device=ids.device), ids.ne(0)], 1)
        embedded = self.embedding(ids) * math.sqrt(self.config["width"])
        x = torch.cat([self.cls.expand(len(ids), -1, -1), embedded], dim=1)
        if self.config["positional"]:
            x = x + self.config["position_scale"] * self.position[:, :x.size(1)]
        x = self.input_drop(x)
        for block in self.blocks:
            x = block(x, valid)
        return self.head(self.output_drop(x[:, 0]))

    def shared_initial_hash(self):
        digest = hashlib.sha256()
        for name, parameter in self.named_parameters():
            if "norm_" not in name:
                digest.update(name.encode())
                digest.update(parameter.detach().cpu().numpy().tobytes())
        return digest.hexdigest()
