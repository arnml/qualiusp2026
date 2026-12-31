"""Write the kernels; they differ from exp32_kaggle.py only in PIN, SMOKE, ARCHS and DEADLINE.

python make_kernels.py <registration commit> <electra deadline in seconds>
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SMALL = 'ARCHS = ("hotpot_minilm6", "minilm6", "minilm12", "tinybert")  # the second kernel has ("electra",)'
EVERY = 'ARCHS = ("hotpot_minilm6", "minilm6", "minilm12", "tinybert", "electra")'


def write(name, slug, text, datasets):
    folder = HERE / "kernels" / name
    folder.mkdir(parents=True, exist_ok=True)
    code = slug.replace("-", "_") + ".py"
    (folder / code).write_text(text, encoding="utf8", newline="\n")
    meta = dict(id=f"arnmoya/{slug}", title=slug.replace("-", " "), code_file=code, language="python",
                kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
                machine_shape="NvidiaTeslaT4", dataset_sources=datasets, competition_sources=[], kernel_sources=[],
                model_sources=[])
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", newline="\n")


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def main(pin, electra_deadline):
    code = (HERE / "exp32_kaggle.py").read_text(encoding="utf8")
    code = swap(code, 'PIN = "REGISTRATION"', f'PIN = "{pin}"')
    data = ["arnmoya/exp21-selector-models"]
    write("small", "exp32-direct-small", code, data)
    electra = swap(code, SMALL, 'ARCHS = ("electra",)  # the second kernel')
    electra = swap(electra, "DEADLINE = 16200 ", f"DEADLINE = {int(electra_deadline)} ")
    write("electra", "exp32-direct-electra", electra, [])
    write("smoke", "exp32-direct-smoke",
          swap(swap(code, "SMOKE = False  #", "SMOKE = True  #"), SMALL, EVERY), data)


if __name__ == "__main__":
    main(*sys.argv[1:])
