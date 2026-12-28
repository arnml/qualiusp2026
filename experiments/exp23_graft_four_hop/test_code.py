"""Synthetic checks of the allocation and of the verdicts of the analysis."""
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from analyze import MODELS, SEEDS, analyze, load

HERE = Path(__file__).resolve().parent
rows = json.loads((HERE / "allocation.json").read_bytes())["test"]
n = len(rows)
assert n == len({r[0] for r in rows}) == 566 and sum(r[2] == "dev" for r in rows) == 166


def fake(one, full, r16, r2):
    """Each argument is the share of questions solved; the same ranking of questions is used by all, so they are nested"""
    u = np.random.default_rng(0).random(n)
    raw = {}
    for s in SEEDS:
        for m, p in zip(MODELS, (one, full, r2, r16)):
            x = np.where(u < p, 4, 9).tolist()
            raw[m, s] = dict(iterative=x, oneshot=x)
    return analyze(raw)


KEEPS = "keeps the gain, within a 3-point tolerance"
x = fake(0.45, 0.65, 0.65, 0.65)
assert x["answer"] == dict(rank16=KEEPS, rank2=KEEPS) and x["share_of_gain_kept"]["rank2"] == 1
x = fake(0.45, 0.65, 0.65, 0.45)
assert x["answer"] == dict(rank16=KEEPS, rank2="not established")
assert x["against_full"]["rank2"]["decision"] == "loses more than 3 points" and x["gain_over_one_shot"]["rank2"]["decision"] == "at most 3 points"
x = fake(0.45, 0.65, 0.45, 0.65)  # rank 2 is judged even when rank 16 fails
assert x["answer"] == dict(rank16="not established", rank2=KEEPS)
x = fake(0.45, 0.45, 0.45, 0.45)  # no gain to keep
assert x["answer"] == dict(rank16="not established", rank2="not established") and x["share_of_gain_kept"] is None
assert x["against_full"]["rank16"]["decision"] == "within 3 points"
assert x["subsets"]["linked_to_fitting"]["full_minus_one_shot"]["n"] == 321 and len(x["without_one_large_group"]) == 5


def seeds_disagree():
    """A positive pooled interval with one negative seed is not 'shown'"""
    raw = {}
    for s in SEEDS:
        for m in MODELS:
            share = 0.45 if m == "question_only" else (0.44 if s == 2 else 0.75)
            x = np.where(np.random.default_rng(0).random(n) < share, 4, 9).tolist()
            raw[m, s] = dict(iterative=x, oneshot=x)
    return analyze(raw)["gain_over_one_shot"]["full"]


e = seeds_disagree()
assert e["ci"][0] > 0 and e["decision"] != "shown"

allocation = hashlib.sha256((HERE / "allocation.json").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
good = [dict(model=m, seed=s, manifest="x", allocation=allocation, iterative=[4] * n, oneshot=[20] * n) for m in MODELS for s in SEEDS]
with tempfile.TemporaryDirectory() as d:
    f = Path(d) / "raw.jsonl"

    def accepted(records):
        f.write_text("".join(json.dumps(r) + "\n" for r in records))
        try:
            load(f)
            return True
        except AssertionError:
            return False

    assert accepted(good)
    for bad in (good[:-1], good + good[:1], good[:-1] + [dict(good[-1], manifest="y")], good[:-1] + [dict(good[-1], allocation="y")],
                good[:-1] + [dict(good[-1], oneshot=[3] * n)], good[:-1] + [dict(good[-1], iterative=[4] * (n - 1))]):
        assert not accepted(bad)
print("analysis checks passed")
