"""Write a Meguru-style model to the KKLM file the Rust engine reads.
Layout: b'KKLM' u32 version u32 header_len, JSON header, zero pad to 64, tensors (each 64-aligned)."""
import json, struct, sys, argparse, torch, numpy as np, paths
from safetensors.torch import load_file

def q8(w):  # per-row absmax int8
    s=w.abs().amax(1).clamp_min(1e-12)/127
    return torch.round(w/s[:,None]).clamp(-127,127).to(torch.int8), s
def q4(w):  # per-row absmax, -7..7
    s=w.abs().amax(1).clamp_min(1e-12)/7
    return torch.round(w/s[:,None]).clamp(-7,7).to(torch.int8), s
def pack_q4(q):  # cols % 64 == 0. Byte j of each 32-byte group holds col j (low nibble) and j+32 (high) as q+8
    r,c=q.shape; u=(q+8).to(torch.uint8).view(r,c//64,2,32)
    return (u[:,:,0]|(u[:,:,1]<<4)).reshape(r,c//2).numpy().tobytes()
def tern(w):  # per-row absmean ternary
    s=w.abs().mean(1).clamp_min(1e-12)
    return torch.round(w/s[:,None]).clamp(-1,1).to(torch.int8), s
def pack_t2(q):  # q in {-1,0,1}, cols % 64 == 0. Byte j of each 16-byte group holds cols j,j+16,j+32,j+48 at bits 0,2,4,6 as q+1
    r,c=q.shape; u=(q+1).to(torch.uint8).view(r,c//64,4,16)
    b=u[:,:,0]|(u[:,:,1]<<2)|(u[:,:,2]<<4)|(u[:,:,3]<<6)
    return b.reshape(r,c//4).numpy().tobytes()

def write(path, cfg, tensors):
    meta=[];blobs=[];off=0
    for name,(dtype,shape,data) in tensors.items():
        pad=(-off)%64; off+=pad; blobs.append(b'\0'*pad)
        meta.append(dict(name=name,dtype=dtype,shape=list(shape),offset=off,nbytes=len(data)))
        blobs.append(data); off+=len(data)
    h=json.dumps(dict(config=cfg,tensors=meta)).encode()
    head=b'KKLM'+struct.pack('<II',1,len(h))+h; head+=b'\0'*((-len(head))%64)
    with open(path,'wb') as f:
        f.write(head); [f.write(b) for b in blobs]

def matrix(w, kind):
    w=w.float()
    if kind=='f32': return ('f32',w.shape,w.numpy().astype('<f4').tobytes())
    if kind=='q8':
        q,s=q8(w); return ('q8',w.shape,q.numpy().tobytes()+s.numpy().astype('<f4').tobytes())
    if kind=='q4':
        q,s=q4(w); return ('q4',w.shape,pack_q4(q)+s.numpy().astype('<f4').tobytes())
    if kind=='t2':
        q,s=tern(w); return ('t2',w.shape,pack_t2(q)+s.numpy().astype('<f4').tobytes())
    raise ValueError(kind)

def export(state, cfg, schedule, out, mats='f32', emb='f32', eos=1):
    f32=lambda t:('f32',t.shape,t.float().numpy().astype('<f4').tobytes())
    T={'emb':matrix(state['emb.weight'],emb),'loop_emb':f32(state['loop_emb']),'norm':f32(state['norm.weight'])}
    names=['prelude']+[f'recur.{i}' for i in range(cfg['recur_layers'])]+['coda']
    for b in names:
        for n in ('n1','n2'): T[f'{b}.{n}']=f32(state[f'{b}.{n}.weight'])
        for n in ('qkv','o','up','down'): T[f'{b}.{n}']=matrix(state[f'{b}.{n}.weight'],mats)
    c={k:cfg[k] for k in ('vocab','d','heads','ffn','recur_layers','ctx')}
    c.update(schedule=list(schedule),eos=eos,rope_base=10000.0,norm_eps=1e-6)
    write(out,c,T)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--src',default=paths.TEACHER)
    ap.add_argument('--ckpt'); ap.add_argument('--schedule',default=None)
    ap.add_argument('--mats',default='f32'); ap.add_argument('--emb',default='f32')
    a=ap.parse_args(); cfg=json.load(open(a.src+'/config.json'))
    st=load_file(a.src+'/model.safetensors')
    if a.ckpt: st.update({k:v for k,v in torch.load(a.ckpt,map_location='cpu').items() if k in st})
    sch=[int(x) for x in a.schedule.split(',')] if a.schedule else list(range(cfg['loops']))
    export(st,cfg,sch,a.out,a.mats,a.emb)
