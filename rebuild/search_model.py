"""Explicit pre/post-norm variants for validation-only recipe selection."""
import math
import torch
from torch import nn
from model import Attention, Classifier


class ResearchBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        w=config['width']; self.pre=config['norm_order']=='pre'; self.residual=config['residual']
        self.attention=Attention(w,config['heads'],config['dropout'])
        self.ff=nn.Sequential(nn.Linear(w,config['ff_width']),nn.GELU(),nn.Dropout(config['dropout']),nn.Linear(config['ff_width'],w))
        self.norm_attention=nn.LayerNorm(w) if config['normalization'] else nn.Identity()
        self.norm_ff=nn.LayerNorm(w) if config['normalization'] else nn.Identity()
        self.attention_drop=nn.Dropout(config['dropout']);self.ff_drop=nn.Dropout(config['dropout'])

    def forward(self,x,valid):
        if self.pre:
            update=self.attention_drop(self.attention(self.norm_attention(x),valid))
            x=x+update if self.residual else update
            update=self.ff_drop(self.ff(self.norm_ff(x)))
            return x+update if self.residual else update
        update=self.attention_drop(self.attention(x,valid))
        x=self.norm_attention(x+update if self.residual else update)
        update=self.ff_drop(self.ff(x))
        return self.norm_ff(x+update if self.residual else update)


class ResearchClassifier(Classifier):
    def __init__(self,vocab_size,config):
        super().__init__(vocab_size,config)
        w=config['width']
        self.blocks=nn.ModuleList([ResearchBlock(config) for _ in range(config['layers'])])
        self.norm_output=nn.LayerNorm(w) if config['normalization'] and config['norm_order']=='pre' else nn.Identity()
        self.position_embedding=nn.Embedding(config['max_len']+1,w) if config['position_kind']=='learned' else None
        if config['pooling']=='meanmax':
            self.head=nn.Sequential(nn.Linear(w*2,w),nn.GELU(),nn.Dropout(config['dropout']),nn.Linear(w,2))
        self.initialize(config['seed'])
        if self.position_embedding is not None:
            # Keep positions on the same scale as unscaled input embeddings.
            with torch.no_grad():
                self.position_embedding.weight.normal_(0,0.02,generator=torch.Generator().manual_seed(config['seed']+7123))

    def forward(self,ids):
        valid=ids.ne(0)
        x=self.embedding(ids)*math.sqrt(self.config['width'])
        if self.config['pooling']=='cls':
            x=torch.cat([self.cls.expand(len(ids),-1,-1),x],1)
            valid=torch.cat([torch.ones(len(ids),1,dtype=torch.bool,device=ids.device),valid],1)
        if self.config['positional']:
            pe=(self.position_embedding(torch.arange(x.size(1),device=x.device))[None]
                if self.position_embedding is not None else self.position[:,:x.size(1)])
            x=x+self.config['position_scale']*pe
        x=self.input_drop(x)
        for block in self.blocks:x=block(x,valid)
        x=self.norm_output(x)
        if self.config['pooling']=='cls':pooled=x[:,0]
        else:
            mask=valid[:,:,None];mean=(x*mask).sum(1)/mask.sum(1).clamp_min(1)
            pooled=mean if self.config['pooling']=='mean' else torch.cat([mean,x.masked_fill(~mask,float('-inf')).max(1).values],1)
        return self.head(self.output_drop(pooled))
