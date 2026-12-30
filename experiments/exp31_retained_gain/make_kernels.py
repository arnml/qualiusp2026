"""Write the two real kernels and the smoke kernel; they differ from exp31_kaggle.py only in SMOKE and ARCHS."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
code = (HERE / "exp31_kaggle.py").read_text(encoding="utf8")
SMALL = 'ARCHS = ("hotpot_minilm6", "minilm6", "minilm12", "tinybert")  # the second kernel has ("electra",)'


def write(folder, slug, text, datasets):
    folder.mkdir(exist_ok=True)
    name = slug.replace("-", "_") + ".py"
    if folder != HERE:
        (folder / name).write_text(text, encoding="utf8", newline="\n")
    meta = dict(id=f"arnmoya/{slug}", title=slug.replace("-", " "), code_file=name if folder != HERE else "exp31_kaggle.py",
                language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
                machine_shape="NvidiaTeslaT4", dataset_sources=datasets, competition_sources=[], kernel_sources=[],
                model_sources=[])
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", newline="\n")


assert code.count(SMALL) == 1 and code.count("SMOKE = False  #") == 1
data = ["arnmoya/exp21-selector-models"]
everything = 'ARCHS = ("hotpot_minilm6", "minilm6", "minilm12", "tinybert", "electra")'
write(HERE, "exp31-gain-small", code, data)
write(HERE / "electra", "exp31-gain-electra", code.replace(SMALL, 'ARCHS = ("electra",)  # the second kernel'), [])
write(HERE / "smoke", "exp31-gain-smoke", code.replace("SMOKE = False  #", "SMOKE = True  #").replace(SMALL, everything), data)
