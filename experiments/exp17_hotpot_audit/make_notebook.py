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
out = home/('exp17_'+PIN[:7])
out.mkdir(exist_ok=True)
def run(*args):
    subprocess.run(args, check=True)
os.chdir(work)
run('git','init','-q')
run('git','fetch','-q','--depth=1','https://github.com/arnml/qualiusp2026.git',PIN)
run('git','checkout','-q','FETCH_HEAD')
assert subprocess.check_output(['git','rev-parse','HEAD']).decode().strip()==PIN
d=work/'experiments/exp17_hotpot_audit'
os.chdir(d)
for name in ['train.py','evaluate.py','data.py']:
    shutil.copyfile(d.parent/'exp16_rank2_replication'/name,d/name)
def fetch(local, remote, digest):
    url='https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/1908d6afbbead072334abe2965f91bd2709910ab/distractor/'+remote+'.parquet'
    path=work/(local+'.parquet')
    run('curl','-fsSL','--retry','3','-o',str(path),url)
    assert sha(path)==digest
fetch('hotpot_validation','validation-00000-of-00001','c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6')
os.environ.update(A1_DIR=str(a1),DATA_DIR=str(work),RESULTS_DIR=str(work),TOKENIZERS_PARALLELISM='false',HF_HUB_DISABLE_PROGRESS_BARS='1')
old=home/'exp16_353fcd8'
tags=['hp_iter','hp_ctrl','hp_ctrl_s1']
def hashes(p):
    return {t:sha(p/t/'model/model.safetensors') for t in tags}
try:
    models=old/'models'
    ref=json.loads((old/'results/eval_hp_test.jsonl').read_text().splitlines()[0])['model_sha']
    reuse={k:v[:16] for k,v in hashes(models).items()}==ref
except (FileNotFoundError,KeyError):
    reuse=False
if not reuse:
    print('Refitting matched models from verified A1')
    models=work/'models'
    fetch('hotpot_train0','train-00000-of-00002','76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68')
    fetch('hotpot_train1','train-00001-of-00002','713661628434fbb19fff7392e2e321e4ed107e3c7c7784d0690946e5f722763f')
    os.environ['MODELS_DIR']=str(models)
    for tag in tags:
        run(sys.executable,'train.py','--ds','hp','--mode',tag.split('_')[1],'--tag',tag,'--seed',str(int(tag.endswith('s1'))))
        shutil.copytree(models/tag,out/'models'/tag,dirs_exist_ok=True)
os.environ['MODELS_DIR']=str(models)
sys.path.insert(0,str(d))
from data import load
from analyze import evaluate
hits={'pin':PIN,'reuse':reuse,'hashes':hashes(models),'versions':[torch.__version__,transformers.__version__,np.__version__]}
for split,other in [('hp_tune',['g_rand_r2','g_noise_r2']),('hp_test',['ctrl_oneshot'])]:
    names=['ctrl_iter','iter_iter','g_r2']+other
    run(sys.executable,'evaluate.py','--ds','hp','--split',split,'--only',*names)
    rows=load(split)
    path=work/('eval_'+split+'.jsonl')
    shutil.copyfile(path,out/path.name)
    for line in path.read_text().splitlines():
        obj=json.loads(line)
        assert obj['ids']==[r['id'] for r in rows] and len(obj['orders'])==len(rows)
        bits=[]
        for row,order in zip(rows,obj['orders']):
            assert sorted(order)==list(range(len(row['gold'])))
            bits.append(int(set(row['chain']).issubset(order[:len(row['chain'])+1])))
        hits[split+'|'+obj['config']]=str(len(bits))+':'+''.join(format(int(''.join(map(str,bits[i:i+4])).ljust(4,'0'),2),'x') for i in range(0,len(bits),4))
(out/'hits.json').write_text(json.dumps(hits))
print('EXP17_HITS',json.dumps(hits))
print('EXP17_RESULT',json.dumps(evaluate(hits)))""".replace("PIN_HERE",pin)
nb = dict(nbformat=4,nbformat_minor=4,metadata={"accelerator":"GPU","colab":{"gpuType":"T4"},"kernelspec":{"name":"python3","display_name":"Python 3"}},
          cells=[dict(cell_type="markdown",metadata={},source=["# Exp17 · HotpotQA exclusion audit\nRun once on a free T4. Verifies A1, reuses verified exp16 models or refits, and saves results to a separate Drive folder."]),
                 dict(cell_type="code",metadata={},execution_count=None,outputs=[],source=code.splitlines(True))])
compile(code,"exp17","exec")
Path(__file__).with_name("exp17_colab.ipynb").write_text(json.dumps(nb,indent=1)+"\n",encoding="utf8")
