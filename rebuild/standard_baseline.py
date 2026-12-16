"""Task-adapted original Transformer encoder, with balanced embedding/position scales.

This is a classifier adaptation, not a reproduction of WMT translation scores.
"""
import hashlib
import math
import torch
from torch import nn
from model import Attention


class StandardBlock(nn.Module):
    def __init__(self,config):
        super().__init__();w=config['width']
        self.residual=config['residual']
        self.attention=Attention(w,config['heads'],config['dropout'])
        self.ff=nn.Sequential(nn.Linear(w,config['ff_width']),nn.ReLU(),
                              nn.Dropout(config['dropout']),nn.Linear(config['ff_width'],w))
        self.attention_drop=nn.Dropout(config['dropout']);self.ff_drop=nn.Dropout(config['dropout'])
        self.norm_attention=nn.LayerNorm(w) if config['normalization'] else nn.Identity()
        self.norm_ff=nn.LayerNorm(w) if config['normalization'] else nn.Identity()

    def forward(self,x,valid):
        update=self.attention_drop(self.attention(x,valid))
        x=self.norm_attention(x+update if self.residual else update)
        update=self.ff_drop(self.ff(x))
        return self.norm_ff(x+update if self.residual else update)


class StandardClassifier(nn.Module):
    def __init__(self,vocab_size,config):
        super().__init__();self.config=dict(config);w=config['width']
        self.embedding=nn.Embedding(vocab_size,w,padding_idx=0)
        self.cls=nn.Parameter(torch.empty(1,1,w))
        self.blocks=nn.ModuleList([StandardBlock(config) for _ in range(config['layers'])])
        self.input_drop=nn.Dropout(config['dropout']);self.output_drop=nn.Dropout(config['dropout'])
        self.head=nn.Linear(w,2)
        position=torch.arange(config['max_len']+1).float()[:,None]
        frequency=torch.exp(torch.arange(0,w,2).float()*(-math.log(10000)/w))
        pe=torch.zeros(config['max_len']+1,w)
        pe[:,0::2]=torch.sin(position*frequency);pe[:,1::2]=torch.cos(position*frequency)
        self.register_buffer('position',pe[None])
        for name,parameter in self.named_parameters():
            offset=int.from_bytes(hashlib.sha256(name.encode()).digest()[:4],'little')
            generator=torch.Generator().manual_seed(config['seed']+offset)
            with torch.no_grad():
                if name.endswith('bias'):parameter.zero_()
                elif 'norm_' in name:parameter.fill_(1)
                elif name in ['cls','embedding.weight']:
                    parameter.normal_(0,1/math.sqrt(w),generator=generator)
                else:nn.init.xavier_uniform_(parameter,generator=generator)
        with torch.no_grad():self.embedding.weight[0].zero_()

    def forward(self,ids):
        w=self.config['width'];valid=torch.cat([torch.ones(len(ids),1,dtype=torch.bool,device=ids.device),ids.ne(0)],1)
        x=torch.cat([self.cls.expand(len(ids),-1,-1),self.embedding(ids)],1)*math.sqrt(w)
        if self.config['positional']:x=x+self.position[:,:x.size(1)]
        x=self.input_drop(x)
        for block in self.blocks:x=block(x,valid)
        return self.head(self.output_drop(x[:,0]))

    def shared_hash(self):
        digest=hashlib.sha256()
        for name,parameter in self.named_parameters():
            if 'norm_' not in name:
                digest.update(name.encode());digest.update(parameter.detach().cpu().numpy().tobytes())
        return digest.hexdigest()
