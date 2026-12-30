"""Checks of the pure parts of exp27_kaggle.py with synthetic rows (no model, no data file)."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "exp25_oracle_bridge"))
import exp25_kaggle as x  # noqa: E402
import exp27_kaggle as m  # noqa: E402

rows = [dict(q=f"q{i}", p=[f"T{i}x{j}. body {i} {j}" for j in range(20)], titles=[f"T{i}x{j}" for j in range(20)],
             chain=list(range(2 + i % 3))) for i in range(60)]
ex = m.examples(rows)
for kind, q, context, p, y in ex:
    i = int(q[1:])
    assert p not in context  # no candidate is one of the passages of its own prefix
    if kind == "right":
        assert context == rows[i]["p"][: len(context)]
    else:
        assert not set(context) & {rows[i]["p"][j] for j in rows[i]["chain"]}
right = [(q, p, y, len(c)) for k, q, c, p, y in ex if k == "right"]
assert right == [(q, p, y, len(c)) for k, q, c, p, y in ex if k == "wrong"]  # same candidates and labels
assert m.examples(rows[:1])  # a single question has no donor

# an oracle scorer solves everything; the same candidates are used with right and wrong prefixes
seen = []


def oracle(idx, t, contexts, pools):
    seen.append([list(p) for p in pools])
    return [np.array([float(j == rows[i]["chain"][t]) for j in pool]) for i, pool in zip(idx, pools)]


assert m.greedy(rows, oracle) == [1] * 60
seen.clear()
assert m.one_step(rows, oracle, wrong=False) == [1.0] * 60
first = list(seen)
seen.clear()
assert m.one_step(rows, oracle, wrong=True) == [1.0] * 60 and seen == first
# a later support counts, except in the strict measure
one = rows[2:3]
later = lambda idx, t, c, pools: [np.array([float(j == one[i]["chain"][-1]) for j in pool]) for i, pool in zip(idx, pools)]
assert m.one_step(one, later, wrong=False) == [1.0] and m.one_step(one, later, wrong=False, strict=True)[0] < 1
assert m.mentioned(rows[0], 1, ["about T0x1 here"]) == 1.0 and m.mentioned(rows[0], 2, ["about T0x1 here"]) == 0.0


def contrasts(rule, q, c, cw, wc=0.0, wcw=0.0, wn=None):
    z = lambda v: dict(mean=v, ci=[v - 0.02, v + 0.02])
    E = {"residual-rule": z(rule), "residual-q_only": z(q), "residual-concat": z(c), "residual-concat_wrong": z(cw)}
    W = {"residual-concat": z(wc), "residual-concat_wrong": z(wcw), "residual-residual_nopenalty": z(wc if wn is None else wn)}
    return dict(exact=E, wrong=W)


assert m.decide(contrasts(0.1, 0.1, 0.05, 0.05)) == "positive"
assert m.decide(contrasts(0.1, 0.1, 0.0, 0.0, 0.1, 0.1)) == "positive"
assert m.decide(contrasts(0.1, 0.1, 0.0, 0.0, 0.1, 0.1, wn=0.0)) == "negative"  # the penalty made no difference
assert m.decide(contrasts(0.01, 0.1, 0.1, 0.1)) == "negative"
assert m.decide(contrasts(0.1, 0.1, -0.1, 0.0, 0.1, 0.1)) == "negative"
assert m.decide(contrasts(0.1, 0.1, 0.0, 0.0)) == "negative"
assert m.decide(contrasts(0.035, 0.1, 0.0, 0.0, 0.035, 0.035)) == "positive"
assert m.decide(contrasts(0.1, 0.1, -0.02, 0.0, 0.1, 0.1)) == "inconclusive"

raw = {s: {k: {name: list(np.random.default_rng([s, i]).integers(0, 2, 60)) for i, name in enumerate(m.SYSTEMS)}
           for k in ("exact", "right", "wrong", "right_strict", "wrong_strict")} for s in range(3)}
out = m.analyze(x, raw, [i // 3 for i in range(60)], [3] * 40 + [4] * 20)
assert out["decision"] in ("positive", "negative", "inconclusive") and len(out["contrasts"]["exact"]) == 6
print("ok")
