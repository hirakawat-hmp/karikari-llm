"""ONNX Runtime baseline: the published INT8 model, same prompt and token count as examples/bench.rs, 1 thread."""
import sys, time, json, numpy as np, onnxruntime as ort
from tokenizers import Tokenizer
import data, paths
d=paths.ONNX
tok=Tokenizer.from_file(d+'/tokenizer.json')
o=ort.SessionOptions(); o.intra_op_num_threads=1; o.inter_op_num_threads=1
s=ort.InferenceSession(d+'/model.int8.onnx',sess_options=o,providers=['CPUExecutionProvider'])
hist=[("こんにちは！今日は寒いですね。","こんにちは！本当に寒いですね。"),("週末は何をしていましたか？","友達と映画を見に行きました。")]
ids=tok.encode(data.prompt_text("どんな映画だったんですか？",hist)).ids
empty=np.empty((42,2,1,8,0,64),np.float32); pre=[];dec=[]
for r in range(int(sys.argv[1]) if len(sys.argv)>1 else 4):
    t0=time.perf_counter(); lg,c=s.run(['logits','present'],{'ids':np.array([ids],np.int64),'past':empty}); t1=time.perf_counter()
    for _ in range(128):
        lg,c=s.run(['logits','present'],{'ids':np.array([[int(lg[0].argmax())]],np.int64),'past':c})
    t2=time.perf_counter()
    if r: pre.append(len(ids)/(t1-t0)); dec.append(128/(t2-t1))
print(json.dumps(dict(model='onnxruntime '+ort.__version__+' int8',prompt_tokens=len(ids),prefill_best=round(max(pre),1),decode_best=round(max(dec),1),decode_median=round(sorted(dec)[len(dec)//2],1))))
