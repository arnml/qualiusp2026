"""Write the Kaggle version of the run (folder kaggle/) from the Colab notebook: python make_kaggle.py

Same commit, checks and scoring code. Only the paths of the inputs and outputs change.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
code = "".join(json.loads((HERE / "exp21_colab.ipynb").read_bytes())["cells"][1]["source"])
for old, new in [
    ("from google.colab import drive\ndrive.mount('/content/drive')\nimport os, sys, subprocess, hashlib, json, shutil\n",
     "import os, sys, subprocess, hashlib, json, shutil\nsubprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'transformers==5.24.1'], check=True)  # as in exp19\n"),
    ("home = Path('/content/drive/MyDrive/qualiusp2026')\n",
     "home = Path('/kaggle/working')\ninputs = next(Path('/kaggle/input').rglob('a1/model.safetensors')).parents[1]\nos.environ['CUDA_VISIBLE_DEVICES'] = '0'\n"),
    ("a1 = next(p for p in [home/'exp02_results/full/model', home/'exp12_inputs/a1'] if (p/'model.safetensors').exists())\n", "a1 = inputs/'a1'\n"),
    ("Path('/content/exp21_'", "Path('/tmp/exp21_'"),
    ("Path('/content/musique_ans_v1.0_train.jsonl')", "Path('/tmp/musique_ans_v1.0_train.jsonl')"),
    ("models = home/'exp19_9d1e9ee/models'\nassert models.is_dir(), 'the fitted models of exp19 must be on this Drive'\n", "models = inputs/'models'\n"),
]:
    assert code.count(old) == 1, old
    code = code.replace(old, new)
assert "/content" not in code
compile(code, "exp21_kaggle", "exec")
out = HERE / "kaggle"
out.mkdir(exist_ok=True)
(out / "exp21_kaggle.py").write_text(code, encoding="utf8", newline="\n")
meta = dict(id="arnmoya/exp21-benefit-by-rank", title="exp21 benefit by rank", code_file="exp21_kaggle.py", language="python", kernel_type="script",
            is_private=True, enable_gpu=True, enable_internet=True, machine_shape="NvidiaTeslaT4",
            dataset_sources=["arnmoya/exp21-selector-models"], competition_sources=[], kernel_sources=[], model_sources=[])
(out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf8", newline="\n")
