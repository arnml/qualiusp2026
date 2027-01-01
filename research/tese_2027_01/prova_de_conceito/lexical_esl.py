"""Premise check for "score the whole set" (exploratory, CPU only, no neural model).

Question: if candidates are scored from cheap signals only, does adding a term for PAIRS of candidates and
normalising over all k-sets recover more exact evidence sets than scoring each candidate alone, and how does it
compare with picking one at a time?

Data: the 1,000-question samples of MuSiQue, HotpotQA and 2WikiMultiHopQA shipped in the public repository
OSU-NLP-Group/HippoRAG (commit d5c8329), reproduce/dataset/. Usage:
    python3 -I -B lexical_esl.py <that folder> <qualiusp2026 clone>
MuSiQue questions in exp35's held-out list are excluded, so that set stays unread.
k (the number of supports) is given, as in the project's other exact-set results.
"""
import json
import math
import re
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

DATA, REPO = Path(sys.argv[1]), Path(sys.argv[2])
TOKEN = re.compile(r"[a-z0-9]+")
NAME = re.compile(r"\b[A-Z][a-zA-Z0-9'\-]{2,}\b")
STOP = set("the a an of in on at to for and or is are was were be by with as from that this which who whom whose what "
           "when where how did does do has have had it its his her their he she they not also after before".split())
UNARY = ("bm25", "q_cover", "title_in_q_frac", "title_in_q")
PAIR = ("title_mention", "text_cosine", "shared_names")


def toks(text):
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


def load(name):
    rows = json.loads((DATA / f"{name}.json").read_bytes())
    held = set()
    if name == "musique":
        h = json.loads((REPO / "experiments/exp35_fair_tuning/heldout.json").read_bytes())

        def walk(o):
            if isinstance(o, str) and "__" in o:
                held.add(o)
            elif isinstance(o, dict):
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)

        walk(h)
        assert held
    out = []
    for r in rows:
        if name == "musique":
            if r["id"] in held:
                continue
            cands = [(p["title"], p["paragraph_text"]) for p in r["paragraphs"]]
            pos = {p["idx"]: i for i, p in enumerate(r["paragraphs"])}
            gold = [pos[d["paragraph_support_idx"]] for d in r["question_decomposition"]]
            subs = r["id"].split("__")[1].split("_")
        else:
            cands = [(t, " ".join(s)) for t, s in r["context"]]
            want = list(dict.fromkeys(t for t, _ in r["supporting_facts"]))
            titles = [t for t, _ in cands]
            if any(titles.count(t) != 1 for t in want):
                continue
            gold = [titles.index(t) for t in want]
            subs = [r["_id"]]
        if len(set(gold)) != len(gold) or not 2 <= len(gold) <= 4 or len(cands) <= len(gold):
            continue
        out.append(dict(q=r["question"], c=cands, gold=gold, subs=subs))
    return out, len(held)


def features(rows):
    docs = [toks(t + " " + x) for r in rows for t, x in r["c"]]
    df = Counter(t for d in docs for t in set(d))
    n_docs, avg = len(docs), sum(map(len, docs)) / len(docs)
    idf = lambda t: math.log(1 + (n_docs - df[t] + 0.5) / (df[t] + 0.5))
    for r in rows:
        q = set(toks(r["q"]))
        qtext = " " + " ".join(TOKEN.findall(r["q"].lower())) + " "
        bags = [Counter(toks(t + " " + x)) for t, x in r["c"]]
        raw_titles = [" ".join(TOKEN.findall(re.sub(r"\(.*?\)", "", t).lower())) for t, _ in r["c"]]
        flat = [" " + " ".join(TOKEN.findall(x.lower())) + " " for _, x in r["c"]]
        names = [{m.lower() for m in NAME.findall(x)} - q - STOP for _, x in r["c"]]
        n = len(r["c"])
        u = np.zeros((n, len(UNARY)))
        qw = sum(idf(t) for t in q) or 1.0
        for i, bag in enumerate(bags):
            length = sum(bag.values())
            u[i, 0] = sum(idf(t) * bag[t] * 2.2 / (bag[t] + 1.2 * (0.25 + 0.75 * length / avg)) for t in q if t in bag)
            u[i, 1] = sum(idf(t) for t in q if t in bag) / qw
            tt = set(raw_titles[i].split()) - STOP
            u[i, 2] = len(tt & q) / len(tt) if tt else 0.0
            u[i, 3] = float(bool(raw_titles[i]) and f" {raw_titles[i]} " in qtext)
        u[:, 0] = (u[:, 0] - u[:, 0].mean()) / (u[:, 0].std() + 1e-9)
        vec = []
        for bag in bags:
            v = {t: (1 + math.log(c)) * idf(t) for t, c in bag.items() if t not in q}
            norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
            vec.append({t: x / norm for t, x in v.items()})
        m = np.zeros((n, n, len(PAIR)))
        for i, j in combinations(range(n), 2):
            a = bool(raw_titles[i]) and f" {raw_titles[i]} " in flat[j]
            b = bool(raw_titles[j]) and f" {raw_titles[j]} " in flat[i]
            small, big = sorted((vec[i], vec[j]), key=len)
            cos = sum(x * big.get(t, 0.0) for t, x in small.items())
            shared = math.log1p(len(names[i] & names[j]))
            m[i, j] = m[j, i] = (float(a or b), cos, shared)
        r["u"], r["m"] = u, m


SUBSETS = {}


def subsets(n, k):
    if (n, k) not in SUBSETS:
        s = np.array(list(combinations(range(n), k)))
        inc = np.zeros((len(s), n))
        inc[np.arange(len(s))[:, None], s] = 1
        pairs = np.array(list(combinations(range(k), 2)))
        SUBSETS[n, k] = (s, inc, s[:, pairs[:, 0]], s[:, pairs[:, 1]])
    return SUBSETS[n, k]


def set_features(r, pair):
    n, k = len(r["c"]), len(r["gold"])
    s, inc, a, b = subsets(n, k)
    phi = inc @ r["u"]
    if pair:
        phi = np.hstack([phi, r["m"][a, b].sum(1)])
    gold = int(np.where((np.sort(s, 1) == np.sort(r["gold"])).all(1))[0][0])
    return phi, gold


def step_features(r):
    """One-at-a-time model: at each step, softmax over what is left; score = unary + pair terms to the picks."""
    orders = [r["gold"]] if len(r["c"]) == 20 else [r["gold"], r["gold"][::-1]]  # MuSiQue supports are ordered
    for order in orders:
        for t in range(len(order)):
            left = [j for j in range(len(r["c"])) if j not in order[:t]]
            link = r["m"][left][:, order[:t]].sum(1) if t else np.zeros((len(left), len(PAIR)))
            yield np.hstack([r["u"][left], link]), left.index(order[t]), 1 / len(orders)


def newton(examples, d, ridge=1.0, iters=30):
    """examples: (matrix of options x features, index of the right one, weight). Maximises the log-likelihood."""
    w = np.zeros(d)

    def loss(w):
        total = 0.5 * ridge * w @ w
        for x, y, weight in examples:
            z = x @ w
            top = z.max()
            total += weight * (top + math.log(np.exp(z - top).sum()) - z[y])
        return total

    current = loss(w)
    for _ in range(iters):
        g, h = ridge * w, ridge * np.eye(d)
        for x, y, weight in examples:
            z = x @ w
            p = np.exp(z - z.max())
            p /= p.sum()
            mean = p @ x
            g += weight * (mean - x[y])
            h += weight * ((x * p[:, None]).T @ x - np.outer(mean, mean))
        step = np.linalg.solve(h, g)
        size = 1.0
        while size > 1e-4:
            new = loss(w - size * step)
            if new <= current:
                break
            size /= 2
        w -= size * step
        if current - new < 1e-7 * max(1.0, abs(current)):
            break
        current = new
    return w


def greedy(r, w):
    picked = []
    for t in range(len(r["gold"])):
        left = [j for j in range(len(r["c"])) if j not in picked]
        link = r["m"][left][:, picked].sum(1) if t else np.zeros((len(left), len(PAIR)))
        picked.append(left[int(np.argmax(np.hstack([r["u"][left], link]) @ w))])
    return set(picked) == set(r["gold"])


def groups(rows):
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in rows:
        for y in r["subs"][1:]:
            parent[find(y)] = find(r["subs"][0])
    names = {}
    return np.array([names.setdefault(find(r["subs"][0]), len(names)) for r in rows])


def compare(a, b, g, draws=10000, flips=20000):
    d = a.astype(float) - b.astype(float)
    u, gi = np.unique(g, return_inverse=True)
    rng = np.random.default_rng(1)
    idx = rng.integers(0, len(u), (draws, len(u)))
    total, count = np.bincount(gi, d), np.bincount(gi)
    boot = total[idx].sum(1) / count[idx].sum(1)
    sign = rng.choice([-1.0, 1.0], (flips, len(u)))
    p = (1 + (np.abs(sign @ total) >= abs(total.sum()) - 1e-9).sum()) / (flips + 1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(points=round(100 * d.mean(), 1), ci=[round(100 * float(lo), 1), round(100 * float(hi), 1)], p=float(p))


def run(name):
    rows, held = load(name)
    features(rows)
    g = groups(rows)
    order = np.random.default_rng(0).permutation(g.max() + 1)
    fold = order[g] % 5
    sets = {pair: [set_features(r, pair) for r in rows] for pair in (False, True)}
    steps = [list(step_features(r)) for r in rows]
    hit = {k: np.zeros(len(rows), bool) for k in ("unary", "set_pairs", "one_at_a_time")}
    weights = []
    for f in range(5):
        train, test = np.where(fold != f)[0], np.where(fold == f)[0]
        for key, pair in (("unary", False), ("set_pairs", True)):
            d = len(UNARY) + (len(PAIR) if pair else 0)
            w = newton([(*sets[pair][i], 1.0) for i in train], d)
            for i in test:
                phi, gold = sets[pair][i]
                hit[key][i] = int(np.argmax(phi @ w)) == gold
            if pair:
                weights.append(w)
        w = newton([e for i in train for e in steps[i]], len(UNARY) + len(PAIR))
        for i in test:
            hit["one_at_a_time"][i] = greedy(rows[i], w)
    k = np.array([len(r["gold"]) for r in rows])
    res = dict(questions=len(rows), groups=int(g.max() + 1), candidates=int(np.median([len(r["c"]) for r in rows])),
               excluded_heldout_ids_listed=held,
               exact={m: {"all": round(100 * float(v.mean()), 1),
                          **{f"k{int(x)}": round(100 * float(v[k == x].mean()), 1) for x in np.unique(k)}}
                      for m, v in hit.items()},
               count_by_k={f"k{int(x)}": int((k == x).sum()) for x in np.unique(k)},
               set_pairs_minus_unary=compare(hit["set_pairs"], hit["unary"], g),
               set_pairs_minus_one_at_a_time=compare(hit["set_pairs"], hit["one_at_a_time"], g),
               weights=dict(zip(UNARY + PAIR, np.round(np.mean(weights, 0), 2).tolist())))
    return res


if __name__ == "__main__":
    out = {}
    for name in ("musique", "hotpotqa", "2wikimultihopqa"):
        out[name] = run(name)
        print(name, json.dumps(out[name]), flush=True)
    (Path(__file__).with_name("lexical_esl.json")).write_text(json.dumps(out, indent=1) + "\n")
