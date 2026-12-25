import json, torch, math, paths
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
class RMSNorm(nn.Module):
    def __init__(s,d): super().__init__(); s.weight=nn.Parameter(torch.ones(d))
    def forward(s,x): return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)*s.weight
class Block(nn.Module):
    def __init__(s,d,h,ffn):
        super().__init__(); s.h=h; s.n1=RMSNorm(d); s.n2=RMSNorm(d)
        s.qkv=nn.Linear(d,3*d,bias=False); s.o=nn.Linear(d,d,bias=False)
        s.up=nn.Linear(d,ffn,bias=False); s.down=nn.Linear(ffn,d,bias=False)
    def forward(s,x,cos,sin):
        b,t,d=x.shape
        q,k,v=s.qkv(s.n1(x)).view(b,t,3,s.h,d//s.h).permute(2,0,3,1,4).unbind(0)
        def rope(z):
            a,c=z.chunk(2,-1); return torch.cat((a*cos-c*sin,c*cos+a*sin),-1)
        y=F.scaled_dot_product_attention(rope(q),rope(k),v,is_causal=True)
        x=x+s.o(y.transpose(1,2).reshape(b,t,d))
        return x+s.down(F.gelu(s.up(s.n2(x)),approximate='tanh'))
class Meguru(nn.Module):
    def __init__(s,cfg,loops=None):
        super().__init__(); d=cfg['d'];h=cfg['heads'];f=cfg['ffn'];v=cfg['vocab']
        s.loops=loops or cfg['loops']; s.emb=nn.Embedding(v,d); s.prelude=Block(d,h,f)
        s.recur=nn.ModuleList(Block(d,h,f) for _ in range(cfg['recur_layers'])); s.coda=Block(d,h,f)
        s.loop_emb=nn.Parameter(torch.zeros(cfg['loops'],d)); s.norm=RMSNorm(d)
        fr=torch.outer(torch.arange(cfg['ctx']).float(),10000**(-torch.arange(0,d//h,2).float()/(d//h)))
        s.register_buffer('cos',fr.cos(),persistent=False); s.register_buffer('sin',fr.sin(),persistent=False)
        s.schedule=list(range(s.loops))
    def hidden(s,ids):
        t=ids.size(1); cos=s.cos[:t]; sin=s.sin[:t]
        import quant
        kind=getattr(s,'emb_kind','f32'); s._E=quant.w_q(s.emb.weight.float(),kind) if kind!='f32' else s.emb.weight
        x=s.prelude(F.embedding(ids,s._E),cos,sin)
        for i in s.schedule:
            x=x+s.loop_emb[i]
            for b in s.recur: x=b(x,cos,sin)
        return s.norm(s.coda(x,cos,sin))
    def forward(s,ids):
        import quant
        h=s.hidden(ids)
        if getattr(s,'emb_kind','f32')!='f32': h=quant.act_q(h.float())
        return h@s._E.T
def load(path=paths.TEACHER,loops=None):
    cfg=json.load(open(path+'/config.json')); m=Meguru(cfg,loops)
    m.load_state_dict(load_file(path+'/model.safetensors'),strict=True); return m.eval(),cfg
