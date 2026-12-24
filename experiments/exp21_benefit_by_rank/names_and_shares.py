"""Exploratory, written after the registered results: bridge names against full passages, and repair against benefit.

python names_and_shares.py > results/names_and_shares.txt
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
raw = {(z["model"], z["seed"]): z for z in map(json.loads, open(HERE / "results/raw.jsonl"))}
g = np.array([k for _, k in json.loads((HERE / "allocation.json").read_bytes())["test"]])
n = np.bincount(g).astype(float)
pick = np.random.default_rng(0).integers(0, len(n), (10000, len(n)))
A = lambda m, k: np.mean([raw[m, s][k] for s in range(3)], 0).astype(float)
boot = lambda x: np.bincount(g, x)[pick].sum(1) / n[pick].sum(1)


def show(name, x):
    lo, hi = np.percentile(boot(x), [2.5, 97.5]) * 100
    print(f"{name:62s} {100 * x.mean():6.1f} [{lo:.1f}, {hi:.1f}]")


C, F = A("question_only", "correct"), A("question_only", "empty")
show("control, names only - no prefix", A("question_only", "names") - F)
for m in ("rank2", "rank16", "evidence"):
    show(f"{m}, correct passages - control with names only", A(m, "correct") - A("question_only", "names"))
    show(f"{m}, correct passages - same model with names only", A(m, "correct") - A(m, "names"))
for m in ("rank2", "rank16", "evidence"):
    total, repair = A(m, "correct") - C, F - C
    lo, hi = np.percentile(boot(repair) / boot(total), [2.5, 97.5]) * 100
    print(f"{m}: change {100 * total.mean():.1f}, repair {100 * repair.mean():.1f}, benefit {100 * (total - repair).mean():.1f}, repair share {100 * repair.mean() / total.mean():.0f}% [{lo:.0f}, {hi:.0f}]")
b2, bf = A("rank2", "correct") - F, A("evidence", "correct") - F
for m in ("rank2", "rank16"):
    b = boot(A(m, "correct") - F) / boot(bf)
    print(f"{m}: share of the full model's benefit {100 * (A(m, 'correct') - F).mean() / bf.mean():.0f}% [{np.percentile(b, 2.5) * 100:.0f}, {np.percentile(b, 97.5) * 100:.0f}]")
r = lambda m: np.mean([np.array(raw[m, s]["iterative"]) <= 5 for s in range(3)], 0).astype(float)
show("recall@5, rank16 - rank2", r("rank16") - r("rank2"))
