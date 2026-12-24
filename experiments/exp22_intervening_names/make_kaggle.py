"""Write the Kaggle script (folder kaggle/), pinned to a commit: python make_kaggle.py <40-character commit>

Setup, checks and the use of two T4s come from the exp20 script. Each fit and each seed of scoring is its own process.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
pin = sys.argv[1]
assert re.fullmatch("[0-9a-f]{40}", pin)
code = (HERE.parent / "exp20_role_contrast/kaggle/exp20_kaggle.py").read_text(encoding="utf8")
old_pin = re.search(r"PIN = '([0-9a-f]{40})'", code)[1]
a, b = code.index("run(sys.executable, 'test_code.py')"), code.index("gpus = queue.Queue()")
code = code[:a] + "run(sys.executable, 'test_cases.py')\ntags = [(k, s) for s in range(5) for k in ('adjacent', 'intervening')]\n" + code[b:]
c = code.index("def fit(tag):")
code = code[:c] + """def fit(tag):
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
(out/'run.json').write_text(json.dumps(meta, indent=1)+'\\n')
print('EXP22_META', json.dumps(meta))
"""
for old, new in ((old_pin, pin), ("experiments/exp20_role_contrast", "experiments/exp22_intervening_names"), ("exp20_'", "exp22_'")):
    assert old in code, old
    code = code.replace(old, new)
assert "exp20" not in code and "score.py" not in code
compile(code, "exp22_kaggle", "exec")
out = HERE / "kaggle"
out.mkdir(exist_ok=True)
(out / "exp22_kaggle.py").write_text(code, encoding="utf8", newline="\n")
meta = json.loads((HERE.parent / "exp20_role_contrast/kaggle/kernel-metadata.json").read_bytes())
meta.update(id="arnmoya/exp22-intervening-names", title="exp22 intervening names", code_file="exp22_kaggle.py")
(out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf8", newline="\n")
