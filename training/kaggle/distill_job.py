# Kaggle job (T4 x2): distill Meguru-30M into 4 loops, then train with ternary matrices and a 4-bit word table.
# GPU 0: float distillation, then quantization-aware training from it. GPU 1: quantization-aware training
# straight from the teacher's weights, for comparison. Outputs in /kaggle/working.
import os, subprocess, sys
STEPS_A = int(os.environ.get('STEPS_A', '6000'))
STEPS_B = int(os.environ.get('STEPS_B', '6000'))
STEPS_C = int(os.environ.get('STEPS_C', '10000'))
REV = os.environ.get('REV', 'claude/project-thread-s2zp0x')
def sh(c): print('+', c, flush=True); subprocess.run(c, shell=True, check=True)
W = '/kaggle/working'; os.chdir(W)
sh(f'git clone -q --depth 1 -b {REV} https://github.com/hirakawat-hmp/karikari-llm src')
sh('pip -q install "tokenizers<1" safetensors')
B = W + '/src/training/base'; os.makedirs(B, exist_ok=True)
sh(f'git clone -q --depth 1 https://github.com/nu-dialogue/real-persona-chat {B}/real-persona-chat')
for f in ['config.json', 'tokenizer.json', 'model.safetensors']:
    sh(f'mkdir -p {B}/Meguru-30M && curl -sSLf -o {B}/Meguru-30M/{f} https://huggingface.co/alfredplpl/Meguru-30M/resolve/90894a32ae5ab74d409dac4329a35d0581270236/{f}')
sh('nvidia-smi --query-gpu=name,memory.total --format=csv')
os.chdir(W + '/src/training')
py = sys.executable
D = 'distill.py --loops 4 --tokens 8192 --eval_every 1000'
# A short run of every path first, so a mistake shows in a minute rather than hours.
sh(f'{py} {D} --steps 20 --quant t2,q4 --out {W}/runs/smoke && {py} export.py {W}/smoke.kklm --ckpt {W}/runs/smoke/model.pt --schedule 0,3,6,9 --mats t2 --emb q4')
gpu0 = (f'CUDA_VISIBLE_DEVICES=0 {py} {D} --steps {STEPS_A} --lr 5e-4 --out {W}/runs/l4 > {W}/l4.log 2>&1'
        f' && {py} export.py {W}/l4-q8.kklm --ckpt {W}/runs/l4/model.pt --schedule 0,3,6,9 --mats q8 --emb q8'
        f' && CUDA_VISIBLE_DEVICES=0 {py} {D} --steps {STEPS_B} --lr 3e-4 --quant t2,q4 --init {W}/runs/l4/model.pt --out {W}/runs/l4-t2q4 > {W}/l4-t2q4.log 2>&1'
        f' && {py} export.py {W}/l4-t2q4.kklm --ckpt {W}/runs/l4-t2q4/model.pt --schedule 0,3,6,9 --mats t2 --emb q4')
gpu1 = (f'CUDA_VISIBLE_DEVICES=1 {py} {D} --steps {STEPS_C} --lr 5e-4 --quant t2,q4 --out {W}/runs/direct-t2q4 > {W}/direct-t2q4.log 2>&1'
        f' && {py} export.py {W}/direct-t2q4.kklm --ckpt {W}/runs/direct-t2q4/model.pt --schedule 0,3,6,9 --mats t2 --emb q4')
p0 = subprocess.Popen(gpu0, shell=True); p1 = subprocess.Popen(gpu1, shell=True)
r0, r1 = p0.wait(), p1.wait()
sh(f'tail -5 {W}/*.log; ls -la {W} {W}/runs/*')
sys.exit(r0 or r1)
