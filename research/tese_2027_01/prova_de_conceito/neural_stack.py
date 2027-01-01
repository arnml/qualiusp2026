"""Premise check, part 4 (exploratory, CPU only): REAL cross-encoder one-shot scores plus cheap links, against the REAL
iterative cross-encoder, on the same MuSiQue dev questions.

Scores and picks are the ones saved in the repository; text is from the public HippoRAG sample.
  set A: exp10 M1 / M1-iter, test and dev300 (290 questions in the sample)
  set B: exp14 rank_dev_fresh, ctrl_oneshot / iter_iter seed 0 (411 questions in the sample)
Only the ten best one-shot scores are kept for set B, so both sets are cut to ten and the rest get (tenth - 1).

Written down before the first run: contrasts are tree - iterative (non-inferiority, -3 points), tree - one-shot,
tree - chain, tree - nocycle, tree - pairsum. Expectation: links add a few points over one-shot and stay well below
iterative. These are dev questions already used by earlier experiments, so nothing here confirms anything.

    python3 -I -B neural_stack.py <HippoRAG reproduce/dataset> <qualiusp2026 clone>
"""
import gzip
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent


def module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


chain = module("chain_baselines")
tree, lex = chain.tree, chain.lex
FEATURES = ("neural", "bm25", "question_idf_cover", "title_in_question", "title_verbatim", "one")
DA, RIDGE = len(FEATURES), 1.0


def saved(repo):
    """{id: (set name, ten best one-shot scores by position, one-shot order, iterative order)}"""
    e = repo / "experiments"
    out = {}
    for split in ("test", "dev300"):
        d = e / "exp10_adaptive_iterative" / "results"
        one = {x["id"]: x for x in map(json.loads, (d / f"rank_M1_{split}.jsonl").read_text().splitlines())}
        it = {x["id"]: x for x in map(json.loads, (d / f"rank_M1-iter_{split}.jsonl").read_text().splitlines())}
        for i, x in one.items():
            out[i] = ("A", x["sel"][:10], x["order"], it[i]["order"])
    with gzip.open(e / "exp14_benefit_router" / "results" / "rank_dev_fresh.jsonl.gz", "rt") as fh:
        rows = {x["config"]: x for x in map(json.loads, fh)}
    one, it = rows["ctrl_oneshot"], rows["iter_iter"]
    assert one["ids"] == it["ids"]
    for i, top, a, b in zip(one["ids"], one["top10"], one["orders"], it["orders"]):
        assert i not in out
        out[i] = ("B", top, a, b)
    return out


def load(repo):
    records = {r["id"]: r for r in json.loads((Path(sys.argv[1]) / "musique.json").read_text(encoding="utf8"))}
    keep = saved(repo)
    rows = []
    for i in sorted(set(keep) & set(records)):
        r, (which, top, order, iterative) = records[i], keep[i]
        paragraphs = sorted(r["paragraphs"], key=lambda p: p["idx"])
        assert [p["idx"] for p in paragraphs] == list(range(len(paragraphs))) and len(order) == len(paragraphs)
        gold = [p["idx"] for p in paragraphs if p["is_supporting"]]
        scores = np.full(len(paragraphs), top[-1] - 1.0)
        scores[order[: len(top)]] = top
        rows.append(dict(id=i, q=r["question"], c=[(p["title"], p["paragraph_text"]) for p in paragraphs], gold=gold,
                         subs=[s["id"] for s in r["question_decomposition"]], neural=scores, which=which,
                         oneshot=order[: len(gold)], iterative=iterative[: len(gold)]))
    return rows


def prepare(rows):
    tree.directed(rows)
    for r in rows:
        n = len(r["c"])
        r["u"] = np.column_stack([r["neural"], r["u"], np.ones(n)])
    lex.UNARY, chain.DA = FEATURES, DA


def linked(rows):
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in rows:
        for s in r["subs"]:
            parent[find(("s", s))] = find(("q", r["id"]))
    names = {}
    return np.array([names.setdefault(find(("q", r["id"])), len(names)) for r in rows])


# ---- linear set models: unary and pairsum

def set_table(r, pairs):
    s = lex.subsets(len(r["c"]), len(r["gold"]))[0]
    F = r["u"][s].sum(1)
    if pairs:
        k = s.shape[1]
        link, ends = 0, 0
        for a in range(k):
            for b in range(a):
                link = link + (r["d"][s[:, a], s[:, b]] + r["d"][s[:, b], s[:, a]]) / 2
                ends = ends + (r["u"][s[:, a]] + r["u"][s[:, b]]) / 2
        F = np.hstack([F, link, ends])
    gold = int(np.where((s == np.sort(r["gold"])).all(1))[0][0])
    return F, gold, 1.0


def fit_linear(train, test, pairs):
    dim = DA + (4 + DA if pairs else 0)
    w = lex.newton([set_table(r, pairs) for r in train], dim)
    hit = []
    for r in test:
        F, gold, _ = set_table(r, pairs)
        hit.append(int(np.argmax(F @ w)) == gold)
    return np.array(hit)


# ---- attachment models: tree and nocycle

def scores(block, a, b, c, chunk=64):
    """tree_crf.scores with log potentials held in [-12, 12]: at 20 the matrix can be singular in 64 bits."""
    s, k = block["s"], block["s"].shape[1]
    for at in range(0, len(block["f"]), chunk):
        f, m = block["f"][at : at + chunk], block["m"][at : at + chunk]
        r = np.exp(np.clip(f @ a, -12, 12))
        A = np.exp(np.clip(m @ b + (f @ c)[:, None, :], -12, 12))
        A[:, np.arange(A.shape[1]), np.arange(A.shape[1])] = 0
        sub = A[:, s[:, :, None], s[:, None, :]]
        L = -sub
        L[..., np.arange(k), np.arange(k)] = r[:, s] + sub.sum(-2)
        yield slice(at, at + chunk), np.linalg.slogdet(L)[1], L, r, sub, f, m

def nll(w, blocks, mode):
    a, b, c = w[:DA], w[DA : DA + 4], w[DA + 4 :]
    total, ga, gb, gc = 0.5 * RIDGE * w @ w, RIDGE * a.copy(), RIDGE * b.copy(), RIDGE * c.copy()
    for block in blocks:
        s = block["s"]
        k = s.shape[1]
        for sl, logdet, L, r, sub, f, m in scores(block, a, b, c):
            diagonal = L[..., np.arange(k), np.arange(k)]
            score = np.log(diagonal).sum(-1) if mode == "nocycle" else logdet
            q = len(score)
            top = score.max(1, keepdims=True)
            logz = top[:, 0] + np.log(np.exp(score - top).sum(1))
            p = np.exp(score - logz[:, None])
            gold = block["gold"][sl]
            total += float((logz - score[np.arange(q), gold]).sum())
            weight = p.copy()
            weight[np.arange(q), gold] -= 1
            if mode == "nocycle":
                diag = 1 / diagonal
                edge = sub * diag[:, :, None, :]
            else:
                inv = np.linalg.inv(L)
                diag = inv[..., np.arange(k), np.arange(k)]
                edge = sub * (diag[:, :, None, :] - np.swapaxes(inv, -1, -2))
            ga += np.einsum("qs,qsk,qskd->d", weight, r[:, s] * diag, f[:, s], optimize=True)
            gb += np.einsum("qs,qsij,qsijd->d", weight, edge, m[:, s[:, :, None], s[:, None, :]], optimize=True)
            gc += np.einsum("qs,qsj,qsjd->d", weight, edge.sum(-2), f[:, s], optimize=True)
    return total, np.concatenate([ga, gb, gc])


def start():
    w = np.zeros(2 * DA + 4)
    w[0] = 1.0  # the root starts as the neural score
    w[DA + 4 + DA - 1] = -3.0  # links start weak
    return w


def fit_attach(train, test, mode):
    w = minimize(nll, start(), args=(tree.pack(train), mode), jac=True, method="L-BFGS-B", options=dict(maxiter=150)).x
    a, b, c = w[:DA], w[DA : DA + 4], w[DA + 4 :]
    hit = []
    for r in test:
        block = tree.pack([r])[0]
        _, logdet, L, *_ = next(scores(block, a, b, c))
        k = block["s"].shape[1]
        score = np.log(L[..., np.arange(k), np.arange(k)]).sum(-1) if mode == "nocycle" else logdet
        hit.append(int(np.argmax(score[0])) == int(block["gold"][0]))
    return np.array(hit)


def fit_chain(train, test):
    w = minimize(chain.nll, start(), args=(train, "tree"), jac=True, method="L-BFGS-B", options=dict(maxiter=150)).x
    return np.array([chain.decode(w, r, "tree") for r in test])


def main():
    """Without extra arguments: runs every fold in 4 processes, then merges. With <seed> <fold>: one fold."""
    repo = Path(sys.argv[2])
    rows = load(repo)
    prepare(rows)
    g = linked(rows)
    folds = Path(tempfile.gettempdir()) / "neural_stack_folds"
    if len(sys.argv) > 3:
        seed, f = int(sys.argv[3]), int(sys.argv[4])
        fold = np.random.default_rng(seed).permutation(g.max() + 1)[g] % 5
        train = [rows[i] for i in np.where(fold != f)[0]]
        index = np.where(fold == f)[0]
        test = [rows[i] for i in index]
        arms = dict(unary=lambda a, b: fit_linear(a, b, False), pairsum=lambda a, b: fit_linear(a, b, True),
                    nocycle=lambda a, b: fit_attach(a, b, "nocycle"), chain=fit_chain,
                    tree=lambda a, b: fit_attach(a, b, "tree"))
        np.savez_compressed(folds / f"s{seed}f{f}.npz", index=index, **{m: fit(train, test) for m, fit in arms.items()})
        return
    chain.check(rows[:5])
    rng = np.random.default_rng(1)
    for mode in ("tree", "nocycle"):  # gradient check
        w = rng.normal(0, 0.3, 2 * DA + 4)
        blocks = tree.pack(rows[:5])
        grad = nll(w, blocks, mode)[1]
        for i in rng.choice(len(w), 6, replace=False):
            e = np.zeros_like(w)
            e[i] = 1e-5
            numeric = (nll(w + e, blocks, mode)[0] - nll(w - e, blocks, mode)[0]) / 2e-5
            assert abs(numeric - grad[i]) < 1e-3 * max(1.0, abs(numeric)), (mode, i, numeric, grad[i])
    folds.mkdir(exist_ok=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    jobs = [(s, f) for s in range(3) for f in range(5)]
    run = lambda j: subprocess.run([sys.executable, "-I", "-B", __file__, *sys.argv[1:3], str(j[0]), str(j[1])], env=env, check=True)
    with ThreadPoolExecutor(4) as pool:
        for j, _ in zip(jobs, pool.map(run, jobs)):
            print("done", j, flush=True)
    k = np.array([len(r["gold"]) for r in rows])
    which = np.array([r["which"] for r in rows])
    score = {}
    for m in ("unary", "pairsum", "nocycle", "chain", "tree"):
        v = np.zeros((3, len(rows)))
        for s, f in jobs:
            z = np.load(folds / f"s{s}f{f}.npz")
            v[s, z["index"]] = z[m]
        score[m] = v.mean(0)  # three fold assignments; a question's score is its mean over them
    for name in ("oneshot", "iterative"):
        score[name] = np.array([set(r[name]) == set(r["gold"]) for r in rows], float)
    groups = {"all": k > 0, "k2": k == 2, "k3": k == 3, "k4": k == 4, "setA": which == "A", "setB": which == "B"}
    out = dict(questions=len(rows), groups=int(g.max() + 1), fold_seeds=3,
               exact={m: {label: round(100 * float(v[q].mean()), 1) for label, q in groups.items()} for m, v in score.items()},
               contrasts={f"tree-{b}": {label: compare(score["tree"][q], score[b][q], g[q]) for label, q in groups.items()}
                          for b in ("iterative", "oneshot", "unary", "chain", "nocycle", "pairsum")},
               others={f"{a}-{b}": compare(score[a], score[b], g) for a, b in
                       (("chain", "iterative"), ("nocycle", "iterative"), ("unary", "oneshot"), ("chain", "unary"))})
    (HERE / "neural_stack.json").write_text(json.dumps(out, indent=1) + "\n")
    np.savez_compressed(HERE / "hits_neural_stack.npz", group=g, k=k, which=which, **score)
    print(json.dumps(out["exact"]))
    print(json.dumps({n: v["all"] for n, v in out["contrasts"].items()}))
    print(json.dumps(out["others"]))


def compare(a, b, g, draws=10_000, flips=20_000):
    """Paired difference in points, group bootstrap interval and group sign-flip p."""
    rng = np.random.default_rng(36)
    g = np.unique(g, return_inverse=True)[1]
    s = np.bincount(g, a - b)
    n = np.bincount(g)
    pick = rng.integers(0, len(s), (draws, len(s)))
    boot = s[pick].sum(1) / n[pick].sum(1)
    signs = rng.choice((-1.0, 1.0), (flips, len(s)))
    p = (1 + (np.abs(signs @ s) >= abs(s.sum()) - 1e-9).sum()) / (1 + flips)
    return dict(points=round(100 * float(s.sum() / n.sum()), 1),
                ci=[round(100 * float(v), 1) for v in np.quantile(boot, (0.025, 0.975))], p=float(p))


if __name__ == "__main__":
    main()
