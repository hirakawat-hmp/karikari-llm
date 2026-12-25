"""Tiny random models in each format, with the logits the engine must reproduce (crates/karikari-llm/tests/)."""
import torch, json, sys
import meguru, quant, export
out=sys.argv[1]
torch.manual_seed(0)
cfg=dict(vocab=200,d=64,heads=2,ffn=128,recur_layers=2,loops=3,ctx=64)
schedule=[0,2,1]
m=meguru.Meguru(cfg)
with torch.no_grad():
    for n,p in m.named_parameters():
        if p.ndim==2: p.normal_(0,0.08)
        elif n=='loop_emb': p.normal_(0,0.3)
        else: p.uniform_(0.5,1.5)
m.schedule=schedule; m.eval()
ids=torch.randint(2,200,(1,20))
state=m.state_dict()
fx={}
for mode,mats,emb in [('f32','f32','f32'),('q8','q8','q8'),('t2','t2','q8'),('q4','q4','q4')]:
    mm=meguru.Meguru(cfg); mm.load_state_dict(state); mm.schedule=schedule; mm.eval()
    quant.apply(mm, 'none' if mode=='f32' else f'{mats},{emb}')
    with torch.no_grad(): lg=mm(ids)[0]
    export.export(state,cfg,schedule,f'{out}/tiny-{mode}.kklm',mats,emb)
    fx[mode]=lg.tolist()
json.dump(dict(ids=ids[0].tolist(),logits=fx),open(f'{out}/tiny.json','w'))
