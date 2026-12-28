import os, sys, subprocess, hashlib, json, time
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'transformers==5.24.1'], check=True)  # as in exp19
from pathlib import Path
import torch, transformers, numpy as np
PIN = '547bfc5398aa6823f387adddd8fd026a08eea4f2'
assert 'T4' in torch.cuda.get_device_name(0)
started = time.time()
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(*args, env=None):
    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    for line in p.stdout:
        if 'it/s' not in line:
            print(line, end='', flush=True)
    assert p.wait() == 0, args
home = Path('/kaggle/working')
inputs = next(Path('/kaggle/input').rglob('a1/model.safetensors')).parents[1]
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
a1 = inputs/'a1'
assert sha(a1/'model.safetensors') == '605c986eb9a9a82b10ac43c43c77b2a0f976c04c7ed40f21cc66f2a5b19d950d'
vocab = json.loads((a1/'tokenizer.json').read_bytes())['model']['vocab']
assert hashlib.sha256(json.dumps(vocab, sort_keys=True).encode()).hexdigest() == 'f21ba7d9e039a58203c4dcbab3b89aacd44946d8dba15c12b61666cf93b786c1'
out = home/('exp23_'+PIN[:7])
out.mkdir(exist_ok=True)
work = Path('/tmp/exp23_'+PIN[:7])
work.mkdir(exist_ok=True)
os.chdir(work)
if not (work/'.git').exists():
    run('git', 'init', '-q')
run('git', 'fetch', '-q', '--depth=1', 'https://github.com/arnml/qualiusp2026.git', PIN)
run('git', 'checkout', '-q', 'FETCH_HEAD')
assert subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode().strip() == PIN
files = {'DEV_FILE': ('musique_ans_v1.0_dev.jsonl', '15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b'),
         'TRAIN': ('musique_ans_v1.0_train.jsonl', '83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a')}
for key, (name, want) in files.items():
    f = Path('/tmp')/name
    if not f.exists() or sha(f) != want:
        run('curl', '-fsSL', '--retry', '3', '-o', str(f), 'https://huggingface.co/datasets/bdsaglam/musique/resolve/22873a405dd809893b22ada0b499299fb612d2df/'+name)
    assert sha(f) == want
    os.environ[key] = str(f)
os.environ.update(PIN=PIN, A1_DIR=str(a1), MODELS_DIR=str(inputs/'models'), OUT=str(out), TOKENIZERS_PARALLELISM='false', HF_HUB_DISABLE_PROGRESS_BARS='1', PYTHONUNBUFFERED='1')
os.chdir(work/'experiments/exp23_graft_four_hop')
run(sys.executable, 'test_code.py')
smoke = Path('/tmp/smoke')
smoke.mkdir(exist_ok=True)
run(sys.executable, 'score.py', env=dict(os.environ, SMOKE='1', OUT=str(smoke)))  # random weights: code path only
run(sys.executable, 'score.py')
run(sys.executable, 'analyze.py', str(out/'raw.jsonl'))
meta = dict(pin=PIN, versions=[sys.version.split()[0], torch.__version__, transformers.__version__, np.__version__], gpu=torch.cuda.get_device_name(0),
            start=started, end=time.time(), raw_sha256=sha(out/'raw.jsonl'))
(out/'run.json').write_text(json.dumps(meta, indent=1)+'\n')
print('EXP23_META', json.dumps(meta))
