"""Generate the T4 notebook from a full Git commit."""
import json
import re
import sys
from pathlib import Path

pin = sys.argv[1]
assert re.fullmatch("[0-9a-f]{40}", pin)
code = """from google.colab import drive
drive.mount('/content/drive')
import os, sys, subprocess, hashlib, json, shutil, tempfile
from pathlib import Path
import torch, transformers, numpy as np
PIN = 'PIN_HERE'
assert 'T4' in torch.cuda.get_device_name(0)
print(torch.__version__, transformers.__version__, np.__version__)
home = Path('/content/drive/MyDrive/qualiusp2026')
a1 = next(p for p in [home/'exp02_results/full/model',home/'exp12_inputs/a1'] if (p/'model.safetensors').exists())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(a1/'model.safetensors') == '605c986eb9a9a82b10ac43c43c77b2a0f976c04c7ed40f21cc66f2a5b19d950d'
work = Path(tempfile.mkdtemp(dir='/content'))
out = home/('exp18_'+PIN[:7])
out.mkdir(exist_ok=True)
def run(*args):
    subprocess.run(args, check=True)
os.chdir(work)
run('git','init','-q')
run('git','fetch','-q','--depth=1','https://github.com/arnml/qualiusp2026.git',PIN)
run('git','checkout','-q','FETCH_HEAD')
assert subprocess.check_output(['git','rev-parse','HEAD']).decode().strip()==PIN
d=work/'experiments/exp18_semantic_conditioning'
assert not (out/'hits.json').exists(), 'already scored'
tokenizer_sha=sha(a1/'tokenizer.json')
print('Drive tokenizer SHA256',tokenizer_sha)
vocab=json.loads((a1/'tokenizer.json').read_bytes())['model']['vocab']
assert hashlib.sha256(json.dumps(vocab,sort_keys=True).encode()).hexdigest()=='f21ba7d9e039a58203c4dcbab3b89aacd44946d8dba15c12b61666cf93b786c1'
train=work/'musique_ans_v1.0_train.jsonl'
url='https://huggingface.co/datasets/bdsaglam/musique/resolve/22873a405dd809893b22ada0b499299fb612d2df/'+train.name
print('Downloading MuSiQue')
try:
    cached=next((p for p in Path('/content').glob('tmp*/'+train.name) if sha(p)=='83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a'),None)
    if cached:
        shutil.copyfile(cached,train)
    else:
        run('curl','-fsSL','--retry','2','-o',str(train),url)
    assert sha(train)=='83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a'
except (subprocess.CalledProcessError,AssertionError):
    run('gdown','-q','1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h','-O','musique.zip')
    run('unzip','-q','musique.zip','-d','raw')
    train=next((work/'raw').rglob(train.name))
assert sha(train)=='83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a'
os.environ.update(A1_DIR=str(a1),OUT=str(out),TRAIN=str(train),TOKENIZERS_PARALLELISM='false',HF_HUB_DISABLE_PROGRESS_BARS='1')
tags=['m1_ctrl','m1_iter_s0']
def hashes(p):
    return {k:sha(p/k/'model/model.safetensors') for k in tags}
ref=json.loads((d.parent/'exp14_benefit_router/results/model_sha.json').read_bytes())
models=home/'exp14_1742d41/models'
reuse=all((models/k/'model/model.safetensors').exists() for k in tags) and hashes(models)==ref
if not reuse:
    print('Refitting the pair from A1')
    models=out/'models'
    e12='975371a6873153deb5a0a4c33c3644579b39dd96'
    run('git','fetch','-q','--depth=1','https://github.com/arnml/qualiusp2026.git',e12)
    fit=work/'fit/experiments/exp12_matched_control'
    fit.mkdir(parents=True)
    for file in ('train.py','data.py','split_ids.json'):
        (fit/file).write_bytes(subprocess.check_output(['git','show',e12+':experiments/exp12_matched_control/'+file]))
    source=fit.parent/'exp08_musique/data'
    source.mkdir(parents=True,exist_ok=True)
    ids=set(json.loads((fit/'split_ids.json').read_bytes())['train'])
    subset=source/train.name
    subset.write_bytes(b''.join(line for line in train.open('rb') if json.loads(line)['id'] in ids))
    assert sha(subset)=='6259adbcb10bc4665e9f963e09b2fe549b6c0e3082c9d511af48544826ae75f0'
    os.environ['MODELS_DIR']=str(models)
    for mode,tag in zip(('ctrl','iter'),tags):
        if not (models/tag/'model/model.safetensors').exists():
            training=subprocess.Popen([sys.executable,'-u',str(fit/'train.py'),'--mode',mode,'--tag',tag,'--seed','0','--n-questions','1000'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            for msg in training.stdout:
                if 'it/s' not in msg:
                    print(msg,end='',flush=True)
            assert training.wait()==0
        print('Finished',tag)
os.environ['MODELS_DIR']=str(models)
meta=dict(pin=PIN,tokenizer_sha=tokenizer_sha,reuse=reuse,hashes=hashes(models),versions=[torch.__version__,transformers.__version__,np.__version__])
(out/'run.json').write_text(json.dumps(meta))
print('Verified pair',meta)
os.chdir(d)
process=subprocess.Popen([sys.executable,'-u','score.py'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
for line in process.stdout:
    print(line,end='',flush=True)
assert process.wait()==0
""".replace("PIN_HERE",pin)
nb = dict(nbformat=4,nbformat_minor=4,metadata={"accelerator":"GPU","colab":{"gpuType":"T4"},"kernelspec":{"name":"python3","display_name":"Python 3"}},
          cells=[dict(cell_type="markdown",metadata={},source=["# Exp18 · Oracle predecessor sensitivity\nRun once on a free T4. Verifies A1, reuses verified exp14 models or refits, and saves results to a separate Drive folder."]),
                 dict(cell_type="code",metadata={},execution_count=None,outputs=[],source=code.splitlines(True))])
compile(code,"exp18","exec")
Path(__file__).with_name("exp18_colab.ipynb").write_text(json.dumps(nb,indent=1)+"\n",encoding="utf8")
