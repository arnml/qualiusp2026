"""Registered analysis of raw.jsonl. Written before any model was fitted or scored."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as student

from items import PATTERNS, TEST, TRAPS, UNSEEN, test_items

HERE = Path(__file__).resolve().parent
SEEDS, RANKS, DRAWS = (0, 1, 2, 3, 4), (1, 2, 4, 8, 16, 32), 10000


def tci(v):
    v = np.asarray(v, float)
    h = student.ppf(0.975, len(v) - 1) * v.std(ddof=1) / len(v) ** 0.5
    return dict(mean=float(v.mean()), ci=[float(v.mean() - h), float(v.mean() + h)])


def analyze(raw):
    # Consecutive items ask for the two verbs of the same passages. A case is that pair: 2 questions x 4 versions.
    items = test_items()[::2]
    split, pattern, rel, draw = (np.array([z[k] for z in items]) for k in ("split", "pattern", "rel", "draw"))
    hard = (split == "test") & np.isin(pattern, UNSEEN)
    steps = json.loads((HERE / "natural.json").read_bytes())
    test19 = json.loads((HERE.parent / "exp19_evidence_controls/allocation.json").read_bytes())["test"]

    def seeds(m):
        return SEEDS if m in ("ordinary", "name_sufficient", "role_contrast") or "_r" in m else (0,)

    def joint(m, key="margins"):
        """A case is solved only if the right person wins in all eight comparisons. Ties count as wrong."""
        return np.array([(np.array(raw[m, s][key]).reshape(-1, 8) > 0).all(1) for s in seeds(m)], float)

    def single(m):
        return np.array([(np.array(raw[m, s]["margins"]).reshape(-1, 8) > 0).mean(1) for s in seeds(m)])

    def traps(x):
        """seeds x relations: share of cases solved in both trap patterns at once"""
        both = np.prod([x[:, (split == "test") & (pattern == p)] for p in TRAPS], 0)
        r, d = (v[(split == "test") & (pattern == TRAPS[0])] for v in (rel, draw))
        assert all((v[(split == "test") & (pattern == TRAPS[1])] == w).all() for v, w in ((rel, r), (draw, d)))
        return np.stack([both[:, r == q].mean(1) for q in range(len(TEST))], 1)

    def by_rel(x, mask):  # seeds x items -> seeds x relations
        return np.stack([x[:, mask & (rel == r)].mean(1) for r in range(len(TEST))], 1)

    def boot(x, group):
        G = max(group) + 1
        n = np.bincount(group, minlength=G)
        d = np.random.default_rng(20).integers(0, G, (DRAWS, G))
        b = np.bincount(group, x, G)[d].sum(1) / n[d].sum(1)
        return dict(mean=float(x.mean()), ci=np.percentile(b, [2.5, 97.5]).tolist())

    res = {}
    # Test 1. Relation taught beyond names, on unseen relations and sentence patterns
    a, b = joint("role_contrast"), joint("name_sufficient")
    d = by_rel(a, hard) - by_rel(b, hard)
    t1 = tci(d.mean(0)) | dict(by_seed=d.mean(1).tolist())
    lo, hi = t1["ci"]
    ok = lo > 0 and min(t1["by_seed"]) > 0
    t1["supported"] = bool(ok)
    t1["decision"] = ("supported, below 10 points" if ok and hi < 0.1 else "supported" if ok else "rejected" if hi < 0.1 else "inconclusive")
    t1["by_pattern"] = {p: tci((by_rel(a, (split == "test") & (pattern == p)) - by_rel(b, (split == "test") & (pattern == p))).mean(0)) for p in PATTERNS}
    t1["both_traps"] = tci((traps(a) - traps(b)).mean(0))
    t1["reading"] = "relation" if ok and t1["both_traps"]["ci"][0] > 0 else "surface rule not excluded" if ok else "no claim"

    # Test 2. Natural steps where a competitor is named
    group = np.array([s[3] for s in steps])
    nat = {m: np.array([raw[m, s]["natural"] for s in SEEDS], float) for m in ("ordinary", "name_sufficient", "role_contrast")}
    e = nat["role_contrast"] - nat["name_sufficient"]
    t2 = boot(e.mean(0), group) | dict(by_seed=e.mean(1).tolist())
    lo, hi = t2["ci"]
    ok2 = lo > 0 and np.mean(np.array(t2["by_seed"]) > 0) >= 0.8
    t2["decision"] = "supported" if ok2 else "rejected" if hi < 0.03 else "inconclusive"
    if not ok:
        t2["decision"] += " (exploratory, test 1 not supported)"
    kind = np.array([s[2] for s in steps])
    t2["by_kind"] = {k: float(e[:, kind == k].mean()) for k in ("both", "competitor_only")}
    t2["against_ordinary"] = boot((nat["role_contrast"] - nat["ordinary"]).mean(0), group)

    # Test 3. No harm to ordinary selection
    g19 = np.array([g for _, g in test19])
    hit = {m: np.array([np.array(raw[m, s]["recall_worst"]) <= 5 for s in SEEDS], float) for m in nat}
    h = hit["role_contrast"] - hit["ordinary"]
    t3 = boot(h.mean(0), g19) | dict(by_seed=h.mean(1).tolist())
    t3["decision"] = "no harm beyond 3 points" if t3["ci"][0] > -0.03 else "harm" if t3["ci"][1] < -0.03 else "inconclusive"
    res["primary"] = dict(relation=t1, natural=t2, no_harm=t3)

    models = ["hotpot_start", "ordinary", "name_sufficient", "role_contrast"] + (["public_568M"] if ("public_568M", 0) in raw else [])
    res["levels"] = {m: dict(
        joint_unseen=tci(by_rel(joint(m), hard).mean(0)), both_traps=tci(traps(joint(m)).mean(0)), version_unseen=float(single(m)[:, hard].mean()),
        joint_grid={f"{s} {p}": float(joint(m)[:, (split == s) & (pattern == p)].mean()) for s in ("train", "test") for p in PATTERNS},
        natural=float(np.mean([raw[m, s]["natural"] for s in seeds(m)])), natural_empty=float(np.mean([raw[m, s]["natural_empty"] for s in seeds(m)])),
        recall5=float(np.mean([np.array(raw[m, s]["recall_worst"]) <= 5 for s in seeds(m)])) if m != "public_568M" else None) for m in models}
    # Rank: share of the joint gain that a rank-r update keeps. Read only if test 1 is supported.
    base, top = by_rel(b, hard), by_rel(a, hard)
    gap, rank = (top - base).mean(), {}
    for k in ("graft", "random"):
        for r in RANKS:
            z = np.array([(np.array(raw[f"{k}_r{r}", s]["hard_margins"]).reshape(-1, 8) > 0).all(1) for s in SEEDS], float)
            hr = rel[hard]
            z = np.stack([z[:, hr == q].mean(1) for q in range(len(TEST))], 1)
            pick = np.random.default_rng(20).integers(0, len(TEST), (DRAWS, len(TEST)))
            num, den = (z - base).mean(0)[pick].mean(1), (top - base).mean(0)[pick].mean(1)
            share = np.where(den > 0, num / np.where(den > 0, den, 1), 0)
            rank[f"{k}_r{r}"] = dict(joint=float(z.mean()), share=float((z - base).mean() / gap) if gap else None, ci=np.percentile(share, [2.5, 97.5]).tolist(),
                                     natural=float(np.mean([raw[f"graft_r{r}", s]["natural"] for s in SEEDS])) if k == "graft" else None)
    res["rank"] = rank
    return res


if __name__ == "__main__":
    raw = {(z["model"], z["seed"]): z for z in map(json.loads, open(sys.argv[1]))}
    assert len(raw) == 1 + 15 + 60 + 1, len(raw)
    text = json.dumps(analyze(raw), indent=1)
    Path(sys.argv[1]).with_name("results.json").write_text(text + "\n", newline="\n")
    print(text)
