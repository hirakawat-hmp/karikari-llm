"""Make golden files for the training engine: one distillation step in float64.

usage: python make_golden.py MEGURU_DIR OUT_DIR [--real]
  default: tiny random config (fast unit test); --real: Meguru-30M weights, B=2,T=64.
Writes OUT_DIR/{config.json, golden.safetensors}.
"""
import sys, json, pathlib, argparse, torch
import torch.nn.functional as F
from safetensors.torch import save_file

ap = argparse.ArgumentParser()
ap.add_argument('meguru_dir'); ap.add_argument('out_dir'); ap.add_argument('--real', action='store_true')
ap.add_argument('--student-loops', type=int, default=4)
a = ap.parse_args()
sys.path.insert(0, a.meguru_dir)
from modeling_meguru import Meguru
torch.manual_seed(0)

if a.real:
    teacher, _ = Meguru.from_directory(a.meguru_dir)
    cfg = dict(teacher.config); B, T = 2, 64
    sl = a.student_loops
else:
    cfg = dict(vocab=512, d=64, heads=2, ffn=128, recur_layers=2, loops=3, ctx=64)
    teacher = Meguru(cfg)
    with torch.no_grad():
        for p in teacher.parameters(): p.normal_(0, 0.05)
        for m in teacher.modules():
            if hasattr(m, 'weight') and m.weight.dim() == 1: m.weight.uniform_(0.5, 1.5)
    B, T, sl = 2, 16, 2
teacher = teacher.double().eval()
scfg = dict(cfg); scfg['loops'] = sl
student = Meguru(scfg).double()
sd = {k: v.clone() for k, v in teacher.state_dict().items()}
sd['loop_emb'] = sd['loop_emb'][:sl].clone()
student.load_state_dict(sd, strict=False); student.train()

ids = torch.randint(0, cfg['vocab'], (B, T))
with torch.no_grad(): tlogits = teacher(ids)
slogits = student(ids)
loss = F.kl_div(F.log_softmax(slogits, -1), F.log_softmax(tlogits, -1), log_target=True, reduction='batchmean')
opt = torch.optim.AdamW(student.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
opt.zero_grad(); loss.backward()
named = dict(student.named_parameters())  # head.weight is tied to emb.weight -> only emb.weight listed
out = {'ids': ids.int(), 'teacher_logits': tlogits.float(), 'student_logits': slogits.detach().float(),
       'loss': loss.detach().float().reshape(1)}
for n, v in teacher.state_dict().items():
    if n != 'head.weight': out['teacher.' + n] = v.float().clone()
for n, p in named.items():
    out['param.' + n] = p.detach().float().clone()
    out['grad.' + n] = p.grad.float().clone()
opt.step()
for n, p in named.items():
    out['updated.' + n] = p.detach().float().clone()
out = {k: v.contiguous() for k, v in out.items()}
o = pathlib.Path(a.out_dir); o.mkdir(parents=True, exist_ok=True)
save_file(out, str(o / 'golden.safetensors'))
meta = dict(teacher=cfg, student=scfg, B=B, T=T, lr=1e-3, betas=[0.9, 0.999], eps=1e-8, weight_decay=0.01,
            loss='kl(teacher||student), batchmean over B', params=list(named))
(o / 'config.json').write_text(json.dumps(meta, indent=1))
print('loss', loss.item(), 'params', list(named))
