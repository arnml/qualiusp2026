"""Registered analysis, written before any fit or score. python decide.py raw_s0.jsonl ... raw_s4.jsonl"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as student

from cases import ARMS, FORMS, HELD_OUT, PATTERNS, TEST, test_items

HERE = Path(__file__).resolve().parent
SEEDS, RANKS = range(5), (1, 2, 4, 8, 16, 32)
MARGIN, SHARE = 0.10, 0.50


LEVEL = 1 - 0.05 / 6  # three constructions, a difference and a level for each


def tci(v, level=0.95):
    v = np.asarray(v, float)
    h = student.ppf((1 + level) / 2, len(v) - 1) * v.std(ddof=1) / len(v) ** 0.5
    return dict(mean=float(v.mean()), ci=[float(v.mean() - h), float(v.mean() + h)])


def analyze(raw):
    cases = test_items()[::2]  # a case is two questions x four versions, eight comparisons
    pattern, rel = np.array([z["pattern"] for z in cases]), np.array([z["rel"] for z in cases])
    held = np.isin(pattern, list(HELD_OUT))

    def solved(m, key="margins"):  # seeds x cases. Ties count as wrong
        return np.array([(np.array(raw[m, s][key]).reshape(-1, 8) > 0).all(1) for s in SEEDS], float)

    def by_rel(x, r):  # seeds x relations
        return np.stack([x[:, r == q].mean(1) for q in range(len(TEST))], 1)

    x = {m: solved(m) for m in ARMS}
    share = {m: {p: by_rel(x[m][:, pattern == p], rel[pattern == p]) for p in PATTERNS} for m in ARMS}
    res = {"constructions": {}}
    for c in FORMS:
        # Both word orders solved for the same people and thing: sixteen comparisons
        i, j = pattern == f"{c}_between", pattern == f"{c}_beside"
        assert (rel[i] == rel[j]).all()
        both = {m: by_rel(x[m][:, i] * x[m][:, j], rel[i]) for m in ARMS}
        gain = both["intervening"] - both["adjacent"]
        t = tci(gain.mean(0), LEVEL) | dict(by_seed=gain.mean(1).tolist())
        lo, hi = t["ci"]
        t["decision"] = "supported" if lo > MARGIN and min(t["by_seed"]) > 0 else "rejected" if hi < MARGIN else "inconclusive"
        u = tci(both["intervening"].mean(0), LEVEL)
        lo, hi = u["ci"]
        u["decision"] = "mostly solved" if lo > SHARE else "mostly not solved" if hi < SHARE else "inconclusive"
        res["constructions"][c] = dict(gain=t, level=u, adjacent=tci(both["adjacent"].mean(0)), taught=t["decision"] == "supported" and u["decision"] == "mostly solved")
    n = sum(v["taught"] for v in res["constructions"].values())
    gains = [v["gain"]["decision"] for v in res["constructions"].values()]
    res["conclusion"] = "all three constructions" if n == 3 else "no useful gain" if gains == ["rejected"] * 3 else "in part or open, reported by construction"
    # Descriptive
    res["levels"] = {m: {p: tci(share[m][p].mean(0)) for p in PATTERNS} for m in share}
    res["difference"] = {p: tci((share["intervening"][p] - share["adjacent"][p]).mean(0)) for p in PATTERNS}
    steps = json.loads((HERE.parent / "exp20_role_contrast/natural.json").read_bytes())
    test19 = json.loads((HERE.parent / "exp19_evidence_controls/allocation.json").read_bytes())["test"]

    def boot(x, group):
        group = np.unique(group, return_inverse=True)[1]
        n = np.bincount(group)
        k = np.random.default_rng(22).integers(0, len(n), (10000, len(n)))
        return dict(mean=float(x.mean()), ci=np.percentile(np.bincount(group, x)[k].sum(1) / n[k].sum(1), [2.5, 97.5]).tolist())

    nat = {m: np.array([raw[m, s]["natural"] for s in SEEDS], float).mean(0) for m in share}
    rec = {m: (np.array([raw[m, s]["recall_worst"] for s in SEEDS]) <= 5).mean(0) for m in share}
    res["natural"] = boot(nat["intervening"] - nat["adjacent"], np.array([s[3] for s in steps])) | {m: float(v.mean()) for m, v in nat.items()}
    res["recall5"] = boot(rec["intervening"] - rec["adjacent"], np.array([g for _, g in test19])) | {m: float(v.mean()) for m, v in rec.items()}
    if "supported" in gains:  # share of held-out cases kept by truncations of the whole update
        top = x["intervening"][:, held].mean()
        res["rank"] = {f"{k}_r{r}": float(solved(f"{k}_r{r}", "held_margins").mean() / top) for k in ("graft", "random") for r in RANKS}
    return res


if __name__ == "__main__":
    raw = {(z["model"], z["seed"]): z for f in sys.argv[1:] for z in map(json.loads, open(f))}
    assert len(raw) == 5 * 14 and len({z["digest"] for z in raw.values()}) == 1, len(raw)
    text = json.dumps(analyze(raw), indent=1)
    Path(sys.argv[1]).with_name("results.json").write_text(text + "\n", newline="\n")
    print(text)
