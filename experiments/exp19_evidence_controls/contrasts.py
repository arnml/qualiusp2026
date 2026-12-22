"""Exploratory, written after the registered result was seen: is role accuracy due to training with the evidence?

Paired differences between selectors over the 24 relation families (Student t, 95%), averaged over the three seeds.
"""
import json
import sys

import numpy as np
from scipy.stats import t as student

from roles import build

raw = {(z["model"], z["seed"]): z for z in map(json.loads, open(sys.argv[1]))}
fam = np.array([i["family"] for i in build()])
sign = np.array([1, 1, -1, -1])


def score(m):
    seeds = (0,) if m == "hotpot_start" else (0, 1, 2)
    w = np.array([np.array(raw[m, s]["roles"])[:, :4] * sign for s in seeds])
    c = np.where(w > 0, 1.0, np.where(w == 0, 0.5, 0.0))
    # Versions 0 and 2 mention the asked person first; 1 and 3 mention that person second
    return dict(
        accuracy=c.mean((0, 2)),
        both_directions=np.mean([(c[..., [0, 2]] == 1).all(2), (c[..., [1, 3]] == 1).all(2)], axis=(0, 1)),
        all_four=(c == 1).all(2).mean(0),
        order_bias=(c[..., [1, 3]].mean(2) - c[..., [0, 2]].mean(2)).mean(0),
    )


def by_family(x):
    return np.array([x[fam == f].mean() for f in np.unique(fam)])


def interval(v):
    h = student.ppf(0.975, len(v) - 1) * v.std(ddof=1) / len(v) ** 0.5
    return dict(mean=round(100 * v.mean(), 1), ci95=[round(100 * (v.mean() - h), 1), round(100 * (v.mean() + h), 1)])


names = ("hotpot_start", "question_only", "mismatched", "evidence", "rank2", "vectors_only")
s = {m: {k: by_family(v) for k, v in score(m).items()} for m in names}
out = dict(levels={m: {k: interval(v) for k, v in s[m].items()} for m in names})
out["differences"] = {
    f"{a}_minus_{b}": {k: interval(s[a][k] - s[b][k]) for k in s[a]}
    for a, b in (("evidence", "question_only"), ("evidence", "mismatched"), ("rank2", "question_only"), ("rank2", "mismatched"),
                 ("mismatched", "question_only"))
}
print(json.dumps(out, indent=1))
