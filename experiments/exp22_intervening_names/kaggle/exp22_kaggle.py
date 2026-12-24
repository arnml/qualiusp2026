import os, sys, subprocess, hashlib, json, shutil, time, queue
from concurrent.futures import ThreadPoolExecutor
START = time.time()
def stamp(*what):
    print(f'[{(time.time()-START)/60:.1f} min]', *what, flush=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'transformers==5.24.1'], check=True)  # as in exp19 and exp21
from pathlib import Path
import torch, transformers, numpy as np
PIN = '51467b19eafab827d008ad6a535946f5cb0c6615'
assert 'T4' in torch.cuda.get_device_name(0)
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(*args):
    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if 'it/s' not in line:
            print(line, end='', flush=True)
    assert p.wait() == 0, args
home = Path('/kaggle/working')
inputs = next(Path('/kaggle/input').rglob('a1/model.safetensors')).parents[1]
a1 = inputs/'a1'
assert sha(a1/'model.safetensors') == '605c986eb9a9a82b10ac43c43c77b2a0f976c04c7ed40f21cc66f2a5b19d950d'
vocab = json.loads((a1/'tokenizer.json').read_bytes())['model']['vocab']
assert hashlib.sha256(json.dumps(vocab, sort_keys=True).encode()).hexdigest() == 'f21ba7d9e039a58203c4dcbab3b89aacd44946d8dba15c12b61666cf93b786c1'
out = home/('exp22_'+PIN[:7])
out.mkdir(exist_ok=True)
work = Path('/tmp/exp22_'+PIN[:7])
work.mkdir(exist_ok=True)
os.chdir(work)
if not (work/'.git').exists():
    run('git', 'init', '-q')
run('git', 'fetch', '-q', '--depth=1', 'https://github.com/arnml/qualiusp2026.git', PIN)
run('git', 'checkout', '-q', 'FETCH_HEAD')
assert subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode().strip() == PIN
d = work/'experiments/exp22_intervening_names'
full = Path('/tmp/musique_ans_v1.0_train.jsonl')
want = '83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a'
if not full.exists() or sha(full) != want:
    run('curl', '-fsSL', '--retry', '3', '-o', str(full), 'https://huggingface.co/datasets/bdsaglam/musique/resolve/22873a405dd809893b22ada0b499299fb612d2df/'+full.name)
assert sha(full) == want
# The recipe reads only the 2,000 registered training questions
data = work/'experiments/exp08_musique/data'
data.mkdir(parents=True, exist_ok=True)
ids = set(json.loads((work/'experiments/exp12_matched_control/split_ids.json').read_bytes())['train'])
(data/full.name).write_bytes(b''.join(x for x in full.open('rb') if json.loads(x)['id'] in ids))
assert sha(data/full.name) == '6259adbcb10bc4665e9f963e09b2fe549b6c0e3082c9d511af48544826ae75f0'
models = out/'models'
os.environ.update(A1_DIR=str(a1), MODELS_DIR=str(models), OUT=str(out), TRAIN=str(full), TOKENIZERS_PARALLELISM='false', HF_HUB_DISABLE_PROGRESS_BARS='1', PYTHONUNBUFFERED='1')
os.chdir(d)
run(sys.executable, 'test_cases.py')
tags = [(k, s) for s in range(5) for k in ('adjacent', 'intervening')]
gpus = queue.Queue()
for g in range(torch.cuda.device_count()):
    gpus.put(g)
def on_gpu(*args, **env):
    g = gpus.get()
    try:
        p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(g), **env})
        assert p.returncode == 0, p.stdout[-3000:]
    finally:
        gpus.put(g)
def fit(tag):
    on_gpu(sys.executable, 'train_arm.py', tag[0], str(tag[1]))
    stamp('fitted', *tag)
def score(s):
    on_gpu(sys.executable, 'score_arms.py', str(s))
    stamp('scored seed', s)
with ThreadPoolExecutor(gpus.qsize()) as pool:
    list(pool.map(fit, tags))
    list(pool.map(score, range(5)))
raw = [out/f'raw_s{s}.jsonl' for s in range(5)]
run(sys.executable, 'decide.py', *map(str, raw))
meta = dict(pin=PIN, versions=[sys.version.split()[0], torch.__version__, transformers.__version__, np.__version__],
            gpu=torch.cuda.get_device_name(0), gpus=torch.cuda.device_count(), minutes=round((time.time()-START)/60, 1),
            models={f'{k}_s{s}': sha(models/f'{k}_s{s}/model/model.safetensors') for k, s in tags}, raw={p.name: sha(p) for p in raw})
(out/'run.json').write_text(json.dumps(meta, indent=1)+'\n')
print('EXP22_META', json.dumps(meta))
