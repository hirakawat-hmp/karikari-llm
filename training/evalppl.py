import sys, torch, math, time
from tokenizers import Tokenizer
import meguru, data, paths
torch.manual_seed(0)
tok=Tokenizer.from_file(paths.TEACHER+'/tokenizer.json')
_,ev=data.split(); S=data.samples(ev,tok,per_dialogue=2)[:400]
teacher,_=meguru.load()
@torch.no_grad()
def run(m, ref=None):
    nll=0;n=0;kl=0;top1=0;outs=[]
    for k,(p,a) in enumerate(S):
        ids=torch.tensor([p+a]); lg=m(ids)[0,len(p)-1:-1].float()
        lp=lg.log_softmax(-1); tgt=torch.tensor(a)
        nll+=-lp[range(len(a)),tgt].sum().item(); n+=len(a)
        if ref is not None:
            r=ref[k]; kl+=(r.exp()*(r-lp)).sum().item(); top1+=(r.argmax(-1)==lp.argmax(-1)).sum().item()
        outs.append(lp)
    return math.exp(nll/n), kl/n, top1/n, outs
t=time.time(); ppl,_,_,ref=run(teacher); print('teacher loops=10 ppl %.3f (%.0fs, %d samples, %d tok)'%(ppl,time.time()-t,len(S),sum(len(a) for _,a in S)),flush=True)
for L in [8,6,5,4,3,2]:
    for name,sch in [('first',list(range(L))),('spread',[round(i*9/(L-1)) for i in range(L)])]:
        teacher.schedule=sch; ppl,kl,t1,_=run(teacher,ref)
        print(f'loops={L} {name} {sch} ppl {ppl:.3f} KL {kl:.4f} top1 {t1:.3f}',flush=True)
