"""Exploratory recount of exp38 by decoy label (PLAN.md). Reads saved picks; runs no model.
usage: python recount.py exp38/design.json exp38/raw.jsonl labels.jsonl|- out.json
labels.jsonl: one {"id", "decoy", "label": "S|U|N", "steps": [step numbers from 1]} per pair; "-" for no labels."""
import json, sys
import numpy as np
design, raw, labels, out = sys.argv[1:5]
new = json.load(open(design))["new"]
R = [json.loads(l) for l in open(raw)]
MODELS, CONDS, SEEDS = ("iterative", "first_step", "oneshot"), ("original", "rename_all", "rename_decoys", "rename_supports"), (0, 1, 2)
got = {(z["model"], z["seed"]): z["picks"] for z in R} | {("first_step", z["seed"]): z["first_step"] for z in R if "first_step" in z}
n = len(new)
exact = {(m, c): np.mean([[set(got[m, s][c][i]) == set(new[i]["chain"]) for i in range(n)] for s in SEEDS], 0) for m in MODELS for c in CONDS}
decoy = {(m, c): np.mean([[bool(set(got[m, s][c][i]) & set(new[i]["decoys"])) for i in range(n)] for s in SEEDS], 0) for m in MODELS for c in CONDS}
inter = lambda d: (d["rename_decoys"] + d["rename_supports"]) / 2 - (d["original"] + d["rename_all"]) / 2

def mean_ci(d, g):  # as exp38: 10,000 draws of whole groups, seed 38
    if not len(d):
        return None
    u, gi = np.unique(g, return_inverse=True)
    num, den = np.bincount(gi, d, len(u)), np.bincount(gi, minlength=len(u)).astype(float)
    rng, draws = np.random.default_rng(38), []
    for at in range(0, 10000, 1000):
        pick = rng.integers(0, len(u), (1000, len(u)))
        c = np.stack([np.bincount(p, minlength=len(u)) for p in pick]).astype(float)
        draws.append((c @ num) / (c @ den))
    return dict(n=len(d), groups=len(u), mean=float(d.mean()), ci=[float(v) for v in np.percentile(np.concatenate(draws), [2.5, 97.5])])

hops = np.array([q["hops"] for q in new])
groups = {k: np.array([q[k] for q in new]) for k in ("group", "whole_file_group")}

def part(mask):
    z = dict(n=int(mask.sum()), hops={str(h): int((mask & (hops == h)).sum()) for h in (2, 3, 4)},
             exact_set={m: {c: float(exact[m, c][mask].mean()) for c in CONDS} for m in MODELS},
             decoy_picked={m: {c: float(decoy[m, c][mask].mean()) for c in CONDS} for m in MODELS})
    for key, g in groups.items():
        v = {f"names_{m}": inter({c: exact[m, c][mask] for c in CONDS}) for m in MODELS}
        v["decoys_renamed_minus_original"] = exact["iterative", "rename_decoys"][mask] - exact["iterative", "original"][mask]
        v["names_from_picks"] = v["names_iterative"] - v["names_first_step"]
        z[key] = {k: mean_ci(d, g[mask]) for k, d in v.items()}
    return z

result = dict(all=part(np.ones(n, bool)))
if labels != "-":
    lab = {}
    for l in map(json.loads, open(labels)):
        assert (l["id"], l["decoy"]) not in lab and l["label"] in "SUN"
        lab[l["id"], l["decoy"]] = l
    assert set(lab) == {(q["id"], k) for q in new for k in q["decoys"]}, "labels must cover every pair once"
    of = [{lab[q["id"], k]["label"] for k in q["decoys"]} for q in new]
    anyS = np.array(["S" in s for s in of])
    result |= dict(counts={v: sum(l["label"] == v for l in lab.values()) for v in "SUN"},
                   no_S=part(~anyS), no_S_no_U=part(np.array([s == {"N"} for s in of])), any_S=part(anyS))
    # lenient: at each step an S decoy answers, it may stand in for that step's gold passage (original names)
    def accepted(q):
        sets = [frozenset(q["chain"])]
        for t, gold in enumerate(q["chain"]):
            subs = [k for k in q["decoys"] if lab[q["id"], k]["label"] == "S" and t + 1 in lab[q["id"], k]["steps"]]
            sets += [s - {gold} | {k} for s in list(sets) for k in subs if gold in s and k not in s]
        return set(sets)
    ok = [accepted(q) for q in new]
    result["lenient_original"] = {}
    for m in MODELS:
        v = np.mean([[frozenset(got[m, s]["original"][i]) in ok[i] for i in range(n)] for s in SEEDS], 0)
        result["lenient_original"][m] = dict(strict=mean_ci(exact[m, "original"], groups["group"]), lenient=mean_ci(v, groups["group"]),
                                             gain=mean_ci(v - exact[m, "original"], groups["group"]))
json.dump(result, open(out, "w"), indent=1)
a = result["all"]["group"]
print({k: (round(100 * v["mean"], 2), [round(100 * x, 1) for x in v["ci"]]) for k, v in a.items()})
