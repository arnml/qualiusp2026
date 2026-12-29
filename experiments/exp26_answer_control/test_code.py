"""Checks of exp26_kaggle.py without a GPU: synthetic rows and scorers, and exp25's saved rows."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "exp25_oracle_bridge"))
import exp25_kaggle as x  # noqa: E402
import exp26_kaggle as m  # noqa: E402


def scorer(salt):
    return lambda pairs: np.array([(hash((salt, q, p)) % 100003) / 100003 for q, p in pairs])


rows = [dict(q=f"q{i}", p=[f"p{i}_{j}" for j in range(20)], chain=[0, 1, 2][: 3], names=[[], ["a"], ["b"]]) for i in range(200)]
# a pair's truncation does not depend on its neighbours
def mode_of(paragraphs, i):
    return next(mode for mode, idx in m.batches(list(range(len(paragraphs))), paragraphs, 2) if i in idx)


assert mode_of([100, 200], 0) == mode_of([100, 650], 0) == "only_first" and mode_of([100, 650], 1) == "longest_first"
assert sorted(i for _, idx in m.batches([3, 1, 2, 0], [10, 600, 10, 10], 2) for i in idx) == [0, 1, 2, 3]

new = {s: m.records(x, rows, scorer(s), scorer(s + 10)) for s in m.SEEDS}
again = {s: m.replay(x, rows, scorer(s), scorer(s + 10)) for s in m.SEEDS}
for s in m.SEEDS:  # with nothing after the question, greedy steps and one pass pick the same set
    assert new[s]["e_only"] == new[s]["e_only_1pass"]
old = {s: dict(q_only=again[s]["q_only"], e_bridge=again[s]["e_bridge"], hop=dict(e_only=again[s]["hop_e_only"])) for s in m.SEEDS}
group, hops = [i // 4 for i in range(200)], [3] * 200
out = m.analyze(x, new, again, old, group, group, hops)
assert out["valid"] and out["decision"] != "void" and out["differing_questions"]["e_only vs e_only_1pass"] == [0, 0, 0]
old[1]["q_only"] = [1 - v for v in old[1]["q_only"]]
out = m.analyze(x, new, again, old, group, group, hops)
assert out["decision"] == "void" and "contrasts" not in out and "exact_set" not in out

# exp25's saved rows have the shape parity() and analyze() expect
saved = HERE.parent / "exp25_oracle_bridge/results"
real = {z["seed"]: z for z in map(json.loads, (saved / "raw.jsonl").read_text().splitlines())}
allocation = json.loads((saved / "allocation.json").read_bytes())
group, hops = [g for _, g in allocation], [int(i[0]) for i, _ in allocation]
again = {s: dict(q_only=real[s]["q_only"], e_bridge=real[s]["e_bridge"], hop_e_only=real[s]["hop"]["e_only"]) for s in m.SEEDS}
fake = {s: dict(real[s], e_only=real[s]["q_only"], e_only_1pass=real[s]["q_only"]) for s in m.SEEDS}
out = m.analyze(x, fake, again, real, group, group, hops)
want = json.loads((saved / "results.json").read_bytes())["contrasts"]["all"]["e_bridge-q_only"]
got = out["contrasts"]["all"]["e_bridge-e_only"]
assert out["valid"] and got["groups"] == want["groups"] and np.allclose([got["mean"], *got["ci"]], [want["mean"], *want["ci"]])
print("ok")
