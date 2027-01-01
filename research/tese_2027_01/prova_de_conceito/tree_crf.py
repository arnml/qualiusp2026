"""Premise check, part 2 (exploratory, CPU only). Written AFTER part 1 showed that an unanchored pair score loses to
picking one at a time on MuSiQue, so nothing here is a confirmation.

Model: the evidence set S is scored by summing over every tree that hangs from the question and spans S. Node j gets
its parent either from the question (weight r_j = exp(a . f_j)) or from another selected candidate i
(weight A_ij = exp(b . m_ij + c . f_j), directed). By the Matrix-Tree theorem the sum over trees is det(L(S)),
    L_jj = r_j + sum_i A_ij,   L_ij = -A_ij,
and P(S) = det L(S) / sum over |S'| = k of det L(S'). The order of the supports is never needed.

    python3 -I -B tree_crf.py <HippoRAG reproduce/dataset> <qualiusp2026 clone>
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("lex", HERE / "lexical_esl.py")
lex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lex)
PAIR = ("j_named_in_i", "i_named_in_j", "text_cosine", "shared_names")
RIDGE = 1.0


def directed(rows):
    """m[i, j] describes the link from i to j: is j's title in i's text, is i's title in j's text, plus the symmetric ones."""
    import re

    lex.features(rows)
    for r in rows:
        n = len(r["c"])
        titles = [" ".join(lex.TOKEN.findall(re.sub(r"\(.*?\)", "", t).lower())) for t, _ in r["c"]]
        flat = [" " + " ".join(lex.TOKEN.findall(x.lower())) + " " for _, x in r["c"]]
        named = np.array([[float(i != j and bool(titles[j]) and f" {titles[j]} " in flat[i]) for j in range(n)] for i in range(n)])
        m = np.zeros((n, n, 4))
        m[:, :, 0], m[:, :, 1], m[:, :, 2:] = named, named.T, r["m"][:, :, 1:]
        r["d"] = m


def pack(rows):
    """Group questions of the same shape so that determinants are computed in one call."""
    shapes = {}
    for r in rows:
        shapes.setdefault((len(r["c"]), len(r["gold"])), []).append(r)
    out = []
    for (n, k), rs in shapes.items():
        s = lex.subsets(n, k)[0]
        gold = np.array([int(np.where((s == np.sort(r["gold"])).all(1))[0][0]) for r in rs])
        out.append(dict(s=s, gold=gold, f=np.stack([r["u"] for r in rs]), m=np.stack([r["d"] for r in rs])))
    return out


def scores(block, a, b, c, chunk=64):
    """Yields (slice, log det per subset, L per subset, r, A) in chunks."""
    s, k = block["s"], block["s"].shape[1]
    for at in range(0, len(block["f"]), chunk):
        f, m = block["f"][at : at + chunk], block["m"][at : at + chunk]
        r = np.exp(np.clip(f @ a, -20, 20))
        logA = m @ b + (f @ c)[:, None, :]
        A = np.exp(np.clip(logA, -20, 20))
        A[:, np.arange(A.shape[1]), np.arange(A.shape[1])] = 0
        sub = A[:, s[:, :, None], s[:, None, :]]  # (q, subsets, k, k)
        L = -sub
        L[..., np.arange(k), np.arange(k)] = r[:, s] + sub.sum(-2)
        yield slice(at, at + chunk), np.linalg.slogdet(L)[1], L, r, sub, f, m


def nll(w, blocks):
    da = len(lex.UNARY)
    a, b, c = w[:da], w[da : da + 4], w[da + 4 :]
    total, ga, gb, gc = 0.5 * RIDGE * w @ w, RIDGE * a.copy(), RIDGE * b.copy(), RIDGE * c.copy()
    for block in blocks:
        s = block["s"]
        k = s.shape[1]
        for sl, logdet, L, r, sub, f, m in scores(block, a, b, c):
            q = len(logdet)
            top = logdet.max(1, keepdims=True)
            logz = top[:, 0] + np.log(np.exp(logdet - top).sum(1))
            p = np.exp(logdet - logz[:, None])
            gold = block["gold"][sl]
            total += float((logz - logdet[np.arange(q), gold]).sum())
            weight = p.copy()
            weight[np.arange(q), gold] -= 1  # expected minus observed
            inv = np.linalg.inv(L)
            diag = inv[..., np.arange(k), np.arange(k)]  # (q, subsets, k)
            root = r[:, s] * diag  # marginal of question -> j
            # marginal of i -> j : A_ij (inv_jj - inv_ji)
            edge = sub * (diag[:, :, None, :] - np.swapaxes(inv, -1, -2))
            ga += np.einsum("qs,qsk,qskd->d", weight, root, f[:, s], optimize=True)
            feats = m[:, s[:, :, None], s[:, None, :]]  # (q, subsets, k, k, 4)
            gb += np.einsum("qs,qsij,qsijd->d", weight, edge, feats, optimize=True)
            gc += np.einsum("qs,qsj,qsjd->d", weight, edge.sum(-2), f[:, s], optimize=True)
    return total, np.concatenate([ga, gb, gc])


def fit(blocks):
    w0 = np.zeros(2 * len(lex.UNARY) + 4)
    return minimize(nll, w0, args=(blocks,), jac=True, method="L-BFGS-B", options=dict(maxiter=120)).x


def predict(rows, w):
    da = len(lex.UNARY)
    a, b, c = w[:da], w[da : da + 4], w[da + 4 :]
    hit = []
    for r in rows:
        block = pack([r])[0]
        logdet = next(scores(block, a, b, c))[1][0]
        hit.append(int(np.argmax(logdet)) == int(block["gold"][0]))
    return np.array(hit)


def greedy_directed(rows_train, rows_test):
    """One at a time with the same directed features, teacher forcing, as the fair comparator."""
    def examples(r):
        orders = [r["gold"]] if len(r["c"]) == 20 else [r["gold"], r["gold"][::-1]]
        for order in orders:
            for t in range(len(order)):
                left = [j for j in range(len(r["c"])) if j not in order[:t]]
                link = r["d"][order[:t]][:, left].sum(0) if t else np.zeros((len(left), 4))
                yield np.hstack([r["u"][left], link]), left.index(order[t]), 1 / len(orders)

    w = lex.newton([e for r in rows_train for e in examples(r)], len(lex.UNARY) + 4)
    hit = []
    for r in rows_test:
        picked = []
        for t in range(len(r["gold"])):
            left = [j for j in range(len(r["c"])) if j not in picked]
            link = r["d"][picked][:, left].sum(0) if t else np.zeros((len(left), 4))
            picked.append(left[int(np.argmax(np.hstack([r["u"][left], link]) @ w))])
        hit.append(set(picked) == set(r["gold"]))
    return np.array(hit)


def check_gradient(blocks):
    rng = np.random.default_rng(0)
    w = rng.normal(0, 0.3, 2 * len(lex.UNARY) + 4)
    value, grad = nll(w, blocks)
    for i in rng.choice(len(w), 5, replace=False):
        e = np.zeros_like(w)
        e[i] = 1e-5
        numeric = (nll(w + e, blocks)[0] - nll(w - e, blocks)[0]) / 2e-5
        assert abs(numeric - grad[i]) < 1e-3 * max(1.0, abs(numeric)), (i, numeric, grad[i])


def run(name):
    rows, _ = lex.load(name)
    directed(rows)
    g = lex.groups(rows)
    fold = np.random.default_rng(0).permutation(g.max() + 1)[g] % 5
    check_gradient(pack(rows[:6]))
    tree, greedy = np.zeros(len(rows), bool), np.zeros(len(rows), bool)
    weights = []
    for f in range(5):
        train = [rows[i] for i in np.where(fold != f)[0]]
        test = [rows[i] for i in np.where(fold == f)[0]]
        w = fit(pack(train))
        weights.append(w)
        tree[fold == f] = predict(test, w)
        greedy[fold == f] = greedy_directed(train, test)
        print(name, "fold", f, flush=True)
    k = np.array([len(r["gold"]) for r in rows])
    by = lambda v: {"all": round(100 * float(v.mean()), 1), **{f"k{int(x)}": round(100 * float(v[k == x].mean()), 1) for x in np.unique(k)}}
    return dict(questions=len(rows), tree=by(tree), one_at_a_time_directed=by(greedy),
                tree_minus_one_at_a_time=lex.compare(tree, greedy, g),
                tree_by_k={f"k{int(x)}": lex.compare(tree[k == x], greedy[k == x], g[k == x]) for x in np.unique(k)})


if __name__ == "__main__":
    out = {}
    for name in ("musique", "hotpotqa", "2wikimultihopqa"):
        out[name] = run(name)
        print(name, json.dumps(out[name]), flush=True)
        (HERE / "tree_crf.json").write_text(json.dumps(out, indent=1) + "\n")
