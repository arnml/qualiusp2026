"""Write the kernels; they differ from exp35_kaggle.py only in PIN, SMOKE and DEADLINE.

python make_kernels.py <registration commit> [deadline in seconds]
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def main(pin, deadline=None):
    code = swap((HERE / "exp35_kaggle.py").read_text(encoding="utf8"), 'PIN = "REGISTRATION"', f'PIN = "{pin}"')
    if deadline:
        code = swap(code, "DEADLINE = 25200 ", f"DEADLINE = {int(deadline)} ")
    for name, text in (("main", code), ("smoke", swap(code, "SMOKE = False\n", "SMOKE = True\n"))):
        folder = HERE / "kernels" / name
        folder.mkdir(parents=True, exist_ok=True)
        slug = f"exp35-fair-{name}"
        file = slug.replace("-", "_") + ".py"
        (folder / file).write_text(text, encoding="utf8", newline="\n")
        meta = dict(id=f"arnmoya/{slug}", title=slug.replace("-", " "), code_file=file, language="python",
                    kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
                    machine_shape="NvidiaTeslaT4", dataset_sources=["arnmoya/exp21-selector-models"],
                    competition_sources=[], kernel_sources=[], model_sources=[])
        (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", newline="\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
