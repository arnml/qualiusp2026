"""Write the Kaggle version of the run (folder kaggle/) from the Colab notebook: python make_kaggle.py

Same commit, checks, fitting and scoring code. Input and output paths change, and the work is shared by two T4s:
each fit is its own process, and scoring is split by seed.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
code = "".join(json.loads((HERE / "exp20_colab.ipynb").read_bytes())["cells"][1]["source"])
a, b = code.index("run(sys.executable, 'score.py', 'start')"), code.index("meta = dict(pin=PIN")
fits = """run(sys.executable, 'score.py', 'start')  # models that need no fit, and an early test of the scoring code
stamp('models without a fit scored')
tags = [(k, s) for s in range(5) for k in ('ordinary', 'name_sufficient', 'role_contrast')]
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
    on_gpu(sys.executable, 'fit.py', tag[0], str(tag[1]))
    stamp('fitted', *tag)
def score(seeds):
    part = out/('part_'+''.join(map(str, seeds)))
    part.mkdir(exist_ok=True)
    shutil.copy(out/'raw.jsonl', part/'raw.jsonl')  # the two models already scored
    on_gpu(sys.executable, '-c', f'import score; score.SEEDS = {seeds}; score.main()', OUT=str(part))
    stamp('scored seeds', *seeds)
    return (part/'raw.jsonl').read_text().splitlines(True)[2:]
with ThreadPoolExecutor(gpus.qsize()) as pool:
    list(pool.map(fit, tags))
"""
code = code[:a] + fits + code[b:]
for old, new in [
    ("from google.colab import drive\ndrive.mount('/content/drive')\nimport os, sys, subprocess, hashlib, json, shutil\n",
     "import os, sys, subprocess, hashlib, json, shutil, time, queue\nfrom concurrent.futures import ThreadPoolExecutor\n"
     "START = time.time()\ndef stamp(*what):\n    print(f'[{(time.time()-START)/60:.1f} min]', *what, flush=True)\n"
     "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'transformers==5.24.1'], check=True)  # as in exp19 and exp21\n"),
    ("home = Path('/content/drive/MyDrive/qualiusp2026')\n",
     "home = Path('/kaggle/working')\ninputs = next(Path('/kaggle/input').rglob('a1/model.safetensors')).parents[1]\n"),
    ("a1 = next(p for p in [home/'exp02_results/full/model', home/'exp12_inputs/a1'] if (p/'model.safetensors').exists())\n", "a1 = inputs/'a1'\n"),
    ("Path('/content/exp20_'", "Path('/tmp/exp20_'"),
    ("Path('/content/musique_ans_v1.0_train.jsonl')", "Path('/tmp/musique_ans_v1.0_train.jsonl')"),
    ("run(sys.executable, 'score.py')\n",
     "with ThreadPoolExecutor(gpus.qsize()) as pool:\n    parts = list(pool.map(score, [(0, 1, 2), (3, 4)]))\n"
     "with (out/'raw.jsonl').open('a', newline='\\n') as f:\n    f.writelines(x for part in parts for x in part)\n"),
    ("print('EXP20_META'", "meta.update(gpus=torch.cuda.device_count(), minutes=round((time.time()-START)/60, 1))\n(out/'run.json').write_text(json.dumps(meta, indent=1)+'\\n')\nprint('EXP20_META'"),
]:
    assert code.count(old) == 1, old
    code = code.replace(old, new)
assert "/content" not in code
compile(code, "exp20_kaggle", "exec")
out = HERE / "kaggle"
out.mkdir(exist_ok=True)
(out / "exp20_kaggle.py").write_text(code, encoding="utf8", newline="\n")
meta = dict(id="arnmoya/exp20-role-contrast", title="exp20 role contrast", code_file="exp20_kaggle.py", language="python", kernel_type="script",
            is_private=True, enable_gpu=True, enable_internet=True, machine_shape="NvidiaTeslaT4",
            dataset_sources=["arnmoya/exp21-selector-models"], competition_sources=[], kernel_sources=[], model_sources=[])
(out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf8", newline="\n")
