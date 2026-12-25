import sys, torch, math, time, random, json, argparse, os
from torch.nn import functional as F
from tokenizers import Tokenizer
import meguru, data, paths
ap=argparse.ArgumentParser()
ap.add_argument('--loops',type=int,default=4); ap.add_argument('--steps',type=int,default=2000)
ap.add_argument('--tokens',type=int,default=4096); ap.add_argument('--lr',type=float,default=3e-4)
ap.add_argument('--out',default='runs/l4'); ap.add_argument('--init',default=None)
ap.add_argument('--quant',default='none'); ap.add_argument('--eval_every',type=int,default=250)
a=ap.parse_args(); os.makedirs(a.out,exist_ok=True)
torch.set_num_threads(4); torch.manual_seed(0); random.seed(0)
tok=Tokenizer.from_file(paths.TEACHER+'/tokenizer.json')
tr,ev=data.split()
train=data.samples(tr,tok,per_dialogue=40,seed=1); random.shuffle(train)
evs=data.samples(ev,tok,per_dialogue=2)[:200]
print('train samples',len(train),'tokens',sum(len(p)+len(x) for p,x in train),flush=True)
T,_=meguru.load(); S,_=meguru.load(loops=a.loops)
L=a.loops; S.schedule=[round(i*9/(L-1)) for i in range(L)] if L>1 else [9]
if a.init: S.load_state_dict(torch.load(a.init),strict=False)
import quant; quant.apply(S,a.quant)
for p in T.parameters(): p.requires_grad=False
def batches():
    i=0
    while True:
        b=[];mx=0
        while True:
            p,x=train[i%len(train)]; n=len(p)+len(x)
            if b and max(mx,n)*(len(b)+1)>a.tokens: break
            b.append((p,x)); mx=max(mx,n); i+=1
        ids=torch.zeros(len(b),mx,dtype=torch.long); m=torch.zeros(len(b),mx,dtype=torch.bool); am=torch.zeros_like(m)
        for j,(p,x) in enumerate(b):
            s=p+x; ids[j,:len(s)]=torch.tensor(s); m[j,:len(s)-1]=True; am[j,len(p)-1:len(s)-1]=True
        yield ids,m,am
@torch.no_grad()
def evaluate():
    S.eval(); nll=0;n=0;kl=0
    for p,x in evs:
        ids=torch.tensor([p+x])
        with torch.autocast('cpu',dtype=torch.bfloat16): s=S(ids); t=T(ids)
        s=s[0,len(p)-1:-1].float().log_softmax(-1); t=t[0,len(p)-1:-1].float().log_softmax(-1)
        nll+=-s[range(len(x)),torch.tensor(x)].sum().item(); n+=len(x); kl+=(t.exp()*(t-s)).sum().item()
    S.train(); return math.exp(nll/n), kl/n
params=[p for p in S.parameters() if p.requires_grad]
opt=torch.optim.AdamW(params,a.lr,weight_decay=0.0,betas=(0.9,0.95))
sched=lambda s: min(1,(s+1)/100)*0.5*(1+math.cos(math.pi*min(s,a.steps)/a.steps))
log=open(a.out+'/log.jsonl','a'); g=batches(); t0=time.time(); S.train(); seen=0
ppl,kl=evaluate(); print(f'step 0 eval ppl {ppl:.3f} KL {kl:.4f}',flush=True)
for step in range(1,a.steps+1):
    for pg in opt.param_groups: pg['lr']=a.lr*sched(step)
    ids,m,am=next(g)
    with torch.no_grad(), torch.autocast('cpu',dtype=torch.bfloat16): tl=T(ids)[m].float().log_softmax(-1)
    with torch.autocast('cpu',dtype=torch.bfloat16): sl=S(ids)[m].float().log_softmax(-1)
    kl=(tl.exp()*(tl-sl)).sum(-1)
    w=1+am[m].float()  # answer tokens count double
    loss=(kl*w).sum()/w.sum()
    loss.backward(); torch.nn.utils.clip_grad_norm_(params,1.0); opt.step(); opt.zero_grad()
    seen+=int(m.sum())
    if step%25==0: print(f'step {step} loss {loss.item():.4f} tok/s {seen/(time.time()-t0):.0f}',flush=True)
    if step%a.eval_every==0 or step==a.steps:
        ppl,ekl=evaluate(); r=dict(step=step,ppl=ppl,kl=ekl,tokens=seen,sec=time.time()-t0)
        print('eval',r,flush=True); log.write(json.dumps(r)+'\n'); log.flush()
        torch.save(S.state_dict(),a.out+'/model.pt')
