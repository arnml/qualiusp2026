"""Generate the Colab notebook from a full commit hash: python make_notebook.py <40-hex commit>"""
import json
import re
import sys
from pathlib import Path

pin = sys.argv[1]
assert re.fullmatch("[0-9a-f]{40}", pin)
code = r"""from google.colab import drive
drive.mount('/content/drive')
import os, sys, subprocess, hashlib, json, shutil
from pathlib import Path
import torch, transformers, numpy as np
PIN = 'PIN_HERE'
assert 'T4' in torch.cuda.get_device_name(0)
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(*args):
    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if 'it/s' not in line:
            print(line, end='', flush=True)
    assert p.wait() == 0, args
home = Path('/content/drive/MyDrive/qualiusp2026')
a1 = next(p for p in [home/'exp02_results/full/model', home/'exp12_inputs/a1'] if (p/'model.safetensors').exists())
assert sha(a1/'model.safetensors') == '605c986eb9a9a82b10ac43c43c77b2a0f976c04c7ed40f21cc66f2a5b19d950d'
vocab = json.loads((a1/'tokenizer.json').read_bytes())['model']['vocab']
assert hashlib.sha256(json.dumps(vocab, sort_keys=True).encode()).hexdigest() == 'f21ba7d9e039a58203c4dcbab3b89aacd44946d8dba15c12b61666cf93b786c1'
out = home/('exp21_'+PIN[:7])
out.mkdir(exist_ok=True)
work = Path('/content/exp21_'+PIN[:7])
work.mkdir(exist_ok=True)
os.chdir(work)
if not (work/'.git').exists():
    run('git', 'init', '-q')
run('git', 'fetch', '-q', '--depth=1', 'https://github.com/arnml/qualiusp2026.git', PIN)
run('git', 'checkout', '-q', 'FETCH_HEAD')
assert subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode().strip() == PIN
d = work/'experiments/exp21_benefit_by_rank'
full = Path('/content/musique_ans_v1.0_train.jsonl')
want = '83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a'
if not full.exists() or sha(full) != want:
    run('curl', '-fsSL', '--retry', '3', '-o', str(full), 'https://huggingface.co/datasets/bdsaglam/musique/resolve/22873a405dd809893b22ada0b499299fb612d2df/'+full.name)
assert sha(full) == want
models = home/'exp19_9d1e9ee/models'
assert models.is_dir(), 'the fitted models of exp19 must be on this Drive'
os.environ.update(PIN=PIN, A1_DIR=str(a1), MODELS_DIR=str(models), OUT=str(out), TRAIN=str(full), TOKENIZERS_PARALLELISM='false', HF_HUB_DISABLE_PROGRESS_BARS='1', PYTHONUNBUFFERED='1')
os.chdir(d)
run(sys.executable, 'test_code.py')
meta = dict(pin=PIN, versions=[sys.version.split()[0], torch.__version__, transformers.__version__, np.__version__], gpu=torch.cuda.get_device_name(0))
old = json.loads((out/'run.json').read_text()) if (out/'run.json').exists() else []
(out/'run.json').write_text(json.dumps(old+[meta], indent=1)+'\n')  # one entry per session
run(sys.executable, 'score.py')
run(sys.executable, 'analyze.py', str(out/'raw.jsonl'))
print('EXP21_META', json.dumps(meta))
print('RAW_SHA256', sha(out/'raw.jsonl'))
""".replace("PIN_HERE", pin)
compile(code, "exp21", "exec")
nb = dict(nbformat=4, nbformat_minor=4,
          metadata={"accelerator": "GPU", "colab": {"gpuType": "T4"}, "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          cells=[dict(cell_type="markdown", metadata={}, source=["# Experiment 21: evidence benefit by rank\nRun on a free T4. If the session stops, run the cell again: scored grafts on Drive are kept."]),
                 dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=code.splitlines(True))])
Path(__file__).with_name("exp21_colab.ipynb").write_text(json.dumps(nb, indent=1) + "\n", encoding="utf8", newline="\n")
