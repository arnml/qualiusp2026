"""Premise check, part 3 (exploratory, CPU only): the strongest step-by-step comparators for tree_crf.py.

Both use the same directed features, a softmax over the remaining candidates at every step (local normalisation),
training that sums over every order of the supports (no order is assumed), and EXACT decoding: the set with the
highest P(S) = sum over orders, computed over subsets, P(S) = sum_j P(S - j) p(j | S - j).

  chain_linear: score(j | picked) = a.f_j + c.f_j [picked not empty] + b.sum_i m_ij
  chain_tree:   score(j | picked) = log( exp(a.f_j) + sum_i exp(b.m_ij + c.f_j) ), the tree model's own attachment
                weight, so the only difference from tree_crf is local against global normalisation

    python3 -I -B chain_baselines.py <HippoRAG reproduce/dataset> <qualiusp2026 clone>
"""
import importlib.util
import json
import sys
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent


def module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tree = module("tree_crf")
lex = tree.lex
DA = len(lex.UNARY)


def state_scores(w, f, m, states, kind):
    """f (n, DA), m (n, n, 4), states (s, t) picked indices with t >= 0. Returns scores (s, n) and their gradient
    parts: d score[s, j] / d (a, b, c) as (s, n, dims)."""
    a, b, c = w[:DA], w[DA : DA + 4], w[DA + 4 :]
    s, t = states.shape
    n = len(f)
    if t == 0:
        score = np.tile(f @ a, (s, 1))
        grad = np.zeros((s, n, len(w)))
        grad[:, :, :DA] = f
        return score, grad
    link = m[states]  # (s, t, n, 4)
    grad = np.zeros((s, n, len(w)))
    if kind == "linear":
        score = f @ (a + c) + link.sum(1) @ b
        grad[:, :, :DA] = f
        grad[:, :, DA : DA + 4] = link.sum(1)
        grad[:, :, DA + 4 :] = f
        return score, grad
    root = np.clip(f @ a, -20, 20)  # (n,)
    edge = np.clip(link @ b + f @ c, -20, 20)  # (s, t, n)
    top = np.maximum(root, edge.max(1))  # (s, n)
    pr, pe = np.exp(root - top), np.exp(edge - top[:, None])
    z = pr + pe.sum(1)
    score = top + np.log(z)
    pr, pe = pr / z, pe / z[:, None]
    grad[:, :, :DA] = pr[:, :, None] * f
    grad[:, :, DA : DA + 4] = np.einsum("stn,stnd->snd", pe, link)
    grad[:, :, DA + 4 :] = pe.sum(1)[:, :, None] * f
    return score, grad


def log_softmax_left(score, states):
    mask = np.zeros(score.shape, bool)
    if states.shape[1]:
        mask[np.arange(len(states))[:, None], states] = True
    score = np.where(mask, -np.inf, score)
    top = score.max(1, keepdims=True)
    return score - top - np.log(np.exp(score - top).sum(1, keepdims=True))


def nll(w, rows, kind):
    total, grad = 0.5 * tree.RIDGE * w @ w, tree.RIDGE * w.copy()
    for r in rows:
        gold, k = r["gold"], len(r["gold"])
        # all subsets of the gold set are the only states the loss visits
        info = {}
        for t in range(k):
            subsets = list(combinations(gold, t))
            states = np.array(subsets, int).reshape(len(subsets), t)
            score, d = state_scores(w, r["u"], r["d"], states, kind)
            logp = log_softmax_left(score, states)
            for row, st in enumerate(states):
                p = np.exp(logp[row])
                info[frozenset(st.tolist())] = (logp[row], d[row], p @ d[row])
        orders = list(permutations(gold))
        logs = np.array([sum(info[frozenset(o[:t])][0][o[t]] for t in range(k)) for o in orders])
        top = logs.max()
        logz = top + np.log(np.exp(logs - top).sum())
        total -= logz
        post = np.exp(logs - logz)
        for o, q in zip(orders, post):
            for t in range(k):
                _, d, mean = info[frozenset(o[:t])]
                grad -= q * (d[o[t]] - mean)
    return total, grad


def decode(w, r, kind):
    n, k = len(r["c"]), len(r["gold"])
    level = {frozenset(): 1.0}
    for t in range(k):
        states = np.array([sorted(s) for s in level], int).reshape(len(level), t)
        score, _ = state_scores(w, r["u"], r["d"], states, kind)
        p = np.exp(log_softmax_left(score, states))
        new = {}
        for row, st in enumerate(states):
            base = level[frozenset(st.tolist())]
            for j in np.flatnonzero(p[row] > 0):
                key = frozenset(st.tolist()) | {int(j)}
                new[key] = new.get(key, 0.0) + base * p[row, j]
        level = new
    return max(level, key=level.get) == frozenset(r["gold"])


def check(rows):
    rng = np.random.default_rng(0)
    w = rng.normal(0, 0.3, 2 * DA + 4)
    for kind in ("linear", "tree"):
        value, grad = nll(w, rows, kind)
        for i in rng.choice(len(w), 5, replace=False):
            e = np.zeros_like(w)
            e[i] = 1e-5
            numeric = (nll(w + e, rows, kind)[0] - nll(w - e, rows, kind)[0]) / 2e-5
            assert abs(numeric - grad[i]) < 1e-3 * max(1.0, abs(numeric)), (kind, i, numeric, grad[i])


def run(name):
    rows, _ = lex.load(name)
    tree.directed(rows)
    g = lex.groups(rows)
    fold = np.random.default_rng(0).permutation(g.max() + 1)[g] % 5
    check(rows[:5])
    hit = {k: np.zeros(len(rows), bool) for k in ("tree", "chain_linear", "chain_tree")}
    for f in range(5):
        train = [rows[i] for i in np.where(fold != f)[0]]
        test_index = np.where(fold == f)[0]
        test = [rows[i] for i in test_index]
        hit["tree"][test_index] = tree.predict(test, tree.fit(tree.pack(train)))
        for kind in ("linear", "tree"):
            w = minimize(nll, np.zeros(2 * DA + 4), args=(train, kind), jac=True, method="L-BFGS-B", options=dict(maxiter=80)).x
            hit[f"chain_{kind}"][test_index] = [decode(w, r, kind) for r in test]
        print(name, "fold", f, flush=True)
    k = np.array([len(r["gold"]) for r in rows])
    by = lambda v: {"all": round(100 * float(v.mean()), 1), **{f"k{int(x)}": round(100 * float(v[k == x].mean()), 1) for x in np.unique(k)}}
    np.savez_compressed(HERE / f"hits_{name}.npz", group=g, k=k, **hit)
    return dict(questions=len(rows), exact={m: by(v) for m, v in hit.items()},
                tree_minus_chain_linear=lex.compare(hit["tree"], hit["chain_linear"], g),
                tree_minus_chain_tree=lex.compare(hit["tree"], hit["chain_tree"], g))


if __name__ == "__main__":
    out = {}
    for name in (sys.argv[3:] or ["hotpotqa", "2wikimultihopqa", "musique"]):
        out[name] = run(name)
        print(name, json.dumps(out[name]), flush=True)
        (HERE / "chain_baselines.json").write_text(json.dumps(out, indent=1) + "\n")
