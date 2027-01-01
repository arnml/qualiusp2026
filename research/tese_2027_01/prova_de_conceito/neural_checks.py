"""Attempts to break the result of neural_stack.py (exploratory, written after seeing it).

  full_A     set A only, with all twenty one-shot scores (no cut to ten)
  A_to_B     fit on set A, score set B; B_to_A the other way. No question of the scored set enters the fit
  no_title   A_to_B and B_to_A without any title signal (no title-mention links, no title features)
  rule       no fit of weights: pick greedily by score + t * [title links to an already picked passage];
             t chosen on one set, applied to the other

    python3 -I -B neural_checks.py <HippoRAG reproduce/dataset> <qualiusp2026 clone>
"""
import importlib.util
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ns", HERE / "neural_stack.py")
ns = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ns)
chain, tree = ns.chain, ns.tree


def data(full_a=False):
    repo = Path(sys.argv[2])
    rows = ns.load(repo)
    if full_a:
        scores = {}
        for split in ("test", "dev300"):
            f = repo / "experiments" / "exp10_adaptive_iterative" / "results" / f"rank_M1_{split}.jsonl"
            scores.update({x["id"]: x for x in map(json.loads, f.read_text().splitlines())})
        rows = [r for r in rows if r["which"] == "A"]
        for r in rows:
            r["neural"] = np.zeros(len(r["c"]))
            r["neural"][scores[r["id"]]["order"]] = scores[r["id"]]["sel"]
    ns.prepare(rows)
    return rows


def strip_titles(rows):
    for r in rows:
        r["d"] = r["d"].copy()
        r["d"][:, :, :2] = 0
        r["u"] = r["u"].copy()
        r["u"][:, [3, 4]] = 0


def exact(r, picks):
    return set(picks) == set(r["gold"])


def job(name):
    if name == "full_A":
        rows = data(True)
        g = ns.linked(rows)
        hit = {m: np.zeros(len(rows), bool) for m in ("chain", "tree")}
        fold = np.random.default_rng(0).permutation(g.max() + 1)[g] % 5
        for f in range(5):
            train = [rows[i] for i in np.where(fold != f)[0]]
            index = np.where(fold == f)[0]
            test = [rows[i] for i in index]
            hit["chain"][index] = ns.fit_chain(train, test)
            hit["tree"][index] = ns.fit_attach(train, test, "tree")
        sets = [(rows, hit)]
    else:
        rows = data()
        if name.startswith("no_title"):
            strip_titles(rows)
        source = name[-1]
        train = [r for r in rows if r["which"] == source]
        test = [r for r in rows if r["which"] != source]
        if name.startswith("rule"):
            def greedy(r, t):
                picked = []
                named = r["d"][:, :, 0] + r["d"][:, :, 1]
                for _ in r["gold"]:
                    s = r["neural"] + (t * (named[picked].max(0) > 0) if picked else 0)
                    s[picked] = -np.inf
                    picked.append(int(np.argmax(s)))
                return exact(r, picked)
            grid = np.arange(0, 12.5, 0.5)
            t = float(grid[np.argmax([np.mean([greedy(r, x) for r in train]) for x in grid])])
            sets = [(test, dict(rule=np.array([greedy(r, t) for r in test])))]
        else:
            sets = [(test, dict(chain=ns.fit_chain(train, test), unary=ns.fit_linear(train, test, False)))]
    rows, hit = sets[0]
    g = ns.linked(rows)
    it = np.array([exact(r, r["iterative"]) for r in rows], float)
    one = np.array([exact(r, r["oneshot"]) for r in rows], float)
    k = np.array([len(r["gold"]) for r in rows])
    out = dict(questions=len(rows), oneshot=round(100 * one.mean(), 1), iterative=round(100 * it.mean(), 1))
    for m, v in hit.items():
        v = v.astype(float)
        out[m] = dict(exact=round(100 * float(v.mean()), 1), minus_iterative=ns.compare(v, it, g),
                      by_k={f"k{int(x)}": [round(100 * float(v[k == x].mean()), 1), round(100 * float(it[k == x].mean()), 1)]
                            for x in np.unique(k)})
    if name.startswith("rule"):
        out["t"] = t
    return name, out


if __name__ == "__main__":
    names = sys.argv[3:] or ["rule_A", "rule_B", "no_title_A", "no_title_B", "A_to_B_A", "B_to_A_B", "full_A"]
    out = {}
    with ProcessPoolExecutor(4, max_tasks_per_child=1) as pool:  # prepare() changes module globals
        for name, result in pool.map(job, names):
            out[name] = result
            print(name, json.dumps(result), flush=True)
            (HERE / "neural_checks.json").write_text(json.dumps(out, indent=1) + "\n")
