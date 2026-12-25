import json, glob, random, paths
def prompt_text(user, history=()):
    lines=[l for u,a in history for l in ('ユーザー: '+u,'アシスタント: '+a)]
    return '\n'.join(lines+['ユーザー: '+user,'アシスタント: '])
def samples(files, tok, per_dialogue=4, seed=0, max_len=512):
    rng=random.Random(seed); eos=tok.token_to_id('<eos>'); out=[]
    for f in files:
        u=[x['text'] for x in json.load(open(f))['utterances']]
        idx=list(range(1,len(u)))
        rng.shuffle(idx)
        for i in idx[:per_dialogue]:
            hist=[]
            j=i-2
            while j-1>=0 and len(hist)<2: hist.insert(0,(u[j-1],u[j])); j-=2
            p=tok.encode(prompt_text(u[i-1],hist)).ids
            a=tok.encode(u[i]).ids+[eos]
            if len(p)+len(a)<=max_len: out.append((p,a))
    return out
def split():
    fs=sorted(glob.glob(paths.RPC+'/real_persona_chat/dialogues/*.json'))
    return fs[:-300], fs[-300:]
