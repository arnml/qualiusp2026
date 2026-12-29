"""Exploratory (2026-12-28): the text's MuSiQue intervals that resample questions, recomputed over linked groups.

Questions that share a subquestion, directly or through others, form one group (as in exp23), within each evaluation set.
Each row prints the estimate, the interval by question (to compare with the text) and the interval by linked group.
Saved per-question outputs only; no model is run and no registered result file is written.

    uv run --no-project --with numpy --with scikit-learn --with scipy --with openai --with tiktoken python linked_group_intervals.py

2WikiMultiHopQA, HotpotQA and the constructed sentences of exp20 are not covered: they have no subquestion identifiers.
Experiments 19, 21 and 23 already resample linked groups.
"""
import contextlib
import gzip
import importlib
import io
import json
import os
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parent.parent
DRAWS = 10000
SUBS = {}
for part in ("dev", "train"):
    with open(EXP / f"exp08_musique/data/musique_ans_v1.0_{part}.jsonl", encoding="utf8") as f:
        for r in map(json.loads, f):
            SUBS[r["id"]] = [d["id"] for d in r["question_decomposition"]]


def groups(ids):
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in ids:
        for y in SUBS[i][1:]:
            parent[find(y)] = find(SUBS[i][0])
    names = {}
    return np.array([names.setdefault(find(SUBS[i][0]), len(names)) for i in ids])


def boots(x, g):
    """Resample whole groups; x is one value per question"""
    draw = np.random.default_rng(0).integers(0, g.max() + 1, (DRAWS, g.max() + 1))
    return np.bincount(g, x)[draw].sum(1) / np.bincount(g)[draw].sum(1)


def interval(v, scale=1):
    lo, hi = np.percentile(v, [2.5, 97.5]) * scale
    return f"[{lo:.3f}, {hi:.3f}]"


def describe(title, ids):
    g = groups(ids)
    size = Counter(g.tolist())
    print(f"\n{title}: {len(ids)} questions, {len(size)} linked groups, largest {max(size.values())}")
    return g


def row(label, x, g):
    x = np.asarray(x, float)
    print(f"  {label}: {x.mean():+.3f} | by question {interval(boots(x, np.arange(len(x))))} | by group {interval(boots(x, g))}")


def share(label, c, k, f, g):
    """(graft - control) / (full - control), in percent"""
    c, k, f = (np.asarray(v, float) for v in (c, k, f))
    out = []
    for gg in (np.arange(len(c)), g):
        num, den = boots(k - c, gg), boots(f - c, gg)
        out.append(interval(num[den > 0] / den[den > 0], 100))
    print(f"  {label}: {100 * (k - c).mean() / (f - c).mean():.1f}% | by question {out[0]} | by group {out[1]}")


def bits(v):
    n, h = v.split(":")
    b = bin(int(h, 16))[2:].zfill(4 * len(h))
    return np.array([int(c) for c in b[: int(n)]], float)


def split_ids(exp, name):
    return json.loads(next(EXP.glob(f"{exp}_*/split_ids.json")).read_text())[name]


def load_module(folder, name):
    """Import an experiment's own analysis, with its data loader, without keeping either for the next one"""
    sys.path.insert(0, str(EXP / folder))
    for m in ("data", name):
        sys.modules.pop(m, None)
    mod = importlib.import_module(name)
    sys.path.pop(0)
    return mod


def capture(mod, call):
    """Run a registered analysis, keep every array it bootstraps, and block its writes"""
    seen, original, write = [], mod.boot, Path.write_text

    def boot(d, *a, **k):
        seen.append(np.array(d, float))
        return original(d, *a, **k)

    mod.boot, Path.write_text = boot, lambda *a, **k: 0
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            call()
    finally:
        mod.boot, Path.write_text = original, write
    return seen


# exp12: matched control, 400 test questions
d = json.loads((EXP / "exp12_matched_control/results/hits_compact.json").read_text())
g = describe("exp12, matched control, recall@5", split_ids("exp12", "test"))
c, k, f, one = (bits(d[f"test|{m}|hit5"]) for m in ("ctrl_iter", "g_r2", "iter_iter", "ctrl_oneshot"))
row("primary: full iterative - control one-shot", f - one, g)
row("gap: full - control, both iterative", f - c, g)
row("repaired: graft - control", k - c, g)
row("graft - control one-shot", k - one, g)
share("recovery", c, k, f, g)

# exp11: earlier unmatched graft
z = {j["config"]: j for j in map(json.loads, (EXP / "exp11_iteration_skill/results/grafts_test.jsonl").open())}
assert z["it_base"]["ids"] == z["it_full"]["ids"] == z["it_r2"]["ids"]
ids = z["it_base"]["ids"]
if not set(ids) <= set(SUBS):  # stored as positions or other keys
    ids = split_ids("exp11", "test")
g = describe("exp11, unmatched graft, recall@5", ids)
share("recovery", z["it_base"]["hit5"], z["it_r2"]["hit5"], z["it_full"]["hit5"], g)

# exp13: the reserved development questions (exploratory in the text)
d = json.loads((EXP / "exp13_cascade/results/hits_compact.json").read_text())
ids = split_ids("exp13", "dev_fresh")
g = describe("exp13, reserved development questions, recall@5", ids)
x = bits(d["dev_fresh|iter_iter|hit5"]) - bits(d["dev_fresh|ctrl_oneshot|hit5"])
row("all: iterative - one-shot", x, g)
for h in (2, 3, 4):
    m = np.array([int(i[0]) == h for i in ids])
    row(f"{h} hops", x[m], np.unique(g[m], return_inverse=True)[1])

# exp14: benefit router, registered analysis rerun on a scratch copy of the saved rankings
with tempfile.TemporaryDirectory() as tmp:
    res = EXP / "exp14_benefit_router/results"
    for p in res.glob("*.jsonl.gz"):
        with gzip.open(p, "rb") as a, open(Path(tmp) / p.name[:-3], "wb") as b:
            shutil.copyfileobj(a, b)
    shutil.copy(res / "model_sha.json", tmp)
    os.environ["RESULTS_DIR"] = tmp
    mod = load_module("exp14_benefit_router", "analyze")
    seen = capture(mod, mod.main)
    del os.environ["RESULTS_DIR"]
g = describe("exp14, unused training questions, recall@5", split_ids("exp14", "b_eval"))
for label, x in zip(("always iterative - one-shot", "benefit cascade - one-shot (primary)",
                     "benefit cascade - hop-count cascade", "benefit cascade - always iterative"), seen):
    row(label, x, g)

# exp15: answer F1 from saved reader answers
mod = load_module("exp15_answer_f1", "generate_f1")
rows = mod.load("dev_fresh")
seen = capture(mod, lambda: mod.report(rows, mod.HERE / "results" / "generation"))
ids = [r["id"] for r in rows]
g = describe("exp15, reserved development questions, answer F1", ids)
long_ = np.array([int(i[0]) >= 3 for i in ids])
two = ~long_
row(">=3 hops, order-controlled (primary)", seen[0], np.unique(g[long_], return_inverse=True)[1])
row(">=3 hops, ranker order", seen[1], np.unique(g[long_], return_inverse=True)[1])
row("all questions", seen[2], g)
row("2 hops", seen[3], np.unique(g[two], return_inverse=True)[1])

# exp10: adaptive stopping
mod = load_module("exp10_adaptive_iterative", "select_stop")
seen = capture(mod, mod.main)
g = describe("exp10, adaptive stopping", split_ids("exp10", "test"))
for t, target in enumerate(("0.90", "0.95")):
    row(f"recall {target}: adaptive - fixed k, tokens", seen[4 * t], g)

# exp18: the allocation excluded shared subquestions, so groups should be single questions
m = json.loads((EXP / "exp18_semantic_conditioning/manifest.json").read_text())
describe("exp18, semantic conditioning", [r[0] for r in m["rows"]])
