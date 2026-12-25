"""Fake quantization that matches the Rust engine's arithmetic, for training and for test fixtures.
Weights: per-row scale, q8 (absmax/127), q4 (absmax/7) or ternary t2 (absmean). Activations: per-row absmax int8.
Gradients pass straight through the rounding."""
import torch
from torch import nn
from torch.nn import functional as F

def ste(x, q): return x + (q - x).detach()
def act_q(x):
    s=x.abs().amax(-1,keepdim=True).clamp_min(1e-12)/127
    return ste(x, torch.round(x/s).clamp(-127,127)*s)
def w_q(w, kind):
    if kind=='q8':
        s=w.abs().amax(1,keepdim=True).clamp_min(1e-12)/127
        return ste(w, torch.round(w/s).clamp(-127,127)*s)
    if kind=='q4':
        s=w.abs().amax(1,keepdim=True).clamp_min(1e-12)/7
        return ste(w, torch.round(w/s).clamp(-7,7)*s)
    if kind=='t2':
        s=w.abs().mean(1,keepdim=True).clamp_min(1e-12)
        return ste(w, torch.round(w/s).clamp(-1,1)*s)
    return w

class QLinear(nn.Linear):
    kind='f32'
    def forward(self,x):
        if self.kind=='f32': return F.linear(x,self.weight)
        return F.linear(act_q(x.float()),w_q(self.weight.float(),self.kind))

def apply(m, mode):
    """mode: 'none', or '<mats>[,<emb>]' such as 't2,q8'."""
    if mode=='none': return m
    mats,_,emb=mode.partition(',')
    for blk in [m.prelude,*m.recur,m.coda]:
        for n in ('qkv','o','up','down'):
            l=getattr(blk,n); l.__class__=QLinear; l.kind=mats
    m.emb_kind=emb or 'f32'
    return m
