"""Exploratory summary asked for by the thesis review (2026-12-22). Uses saved per-question outcomes only.

For each evaluation: the gap (full minus control, both iterative), the part repaired by the rank-2 graft, recovery, draws with a
nonpositive gap, and the two iterative selectors against one-shot selection. On exp19 also the gain from correct evidence.
"""
import json
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parent.parent
DRAWS = 10000


def bits(v):
    n, h = v.split(":")
    b = bin(int(h, 16))[2:].zfill(4 * len(h))
    return np.array([int(c) for c in b[: int(n)]], float)


def summary(name, base, graft, full, one, group=None):
    """Arrays are questions (already averaged over seeds). Questions, or linked groups of questions, are resampled together."""
    group = np.arange(len(base)) if group is None else group
    G = group.max() + 1
    n = np.bincount(group, minlength=G)
    draw = np.random.default_rng(0).integers(0, G, (DRAWS, G))
    den_n = n[draw].sum(1)

    def boot(x):
        return np.bincount(group, x, G)[draw].sum(1) / den_n

    def show(x):
        lo, hi = np.percentile(boot(x), [2.5, 97.5])
        return f"{100 * x.mean():+.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"

    gap, rep = boot(full - base), boot(graft - base)
    ratio = np.where(gap > 0, rep / np.where(gap > 0, gap, 1), 0)
    r = (graft - base).mean() / (full - base).mean()
    print(f"{name} (n={len(base)}): gap {show(full - base)} | repaired {show(graft - base)} | recovery {100 * r:.1f}% "
          f"[{100 * np.percentile(ratio, 2.5):.1f}, {100 * np.percentile(ratio, 97.5):.1f}] nonpositive gaps {(gap <= 0).sum()}/{DRAWS}")
    print(f"    against one-shot: graft {show(graft - one)} | full {show(full - one)} | graft - full {show(graft - full)}")


d = json.loads((EXP / "exp12_matched_control/results/hits_compact.json").read_text())
ids = json.loads((EXP / "exp12_matched_control/split_ids.json").read_text())["test"]
g = {k: bits(d[f"test|{k}|hit5"]) for k in ("ctrl_iter", "g_r2", "iter_iter", "ctrl_oneshot")}
summary("MuSiQue exp12 R@5", *g.values())
hop = np.array([int(i[0]) for i in ids])
for h in (2, 3, 4):
    summary(f"  {h} hops", *(v[hop == h] for v in g.values()))
d = json.loads((EXP / "exp16_rank2_replication/results/hits_compact.json").read_text())
summary("2Wiki exp16 R@(gold+1)", *(bits(d[f"tw_test|{k}"]) for k in g))
d = json.loads((EXP / "exp17_hotpot_audit/results/hits.json").read_text())
summary("HotpotQA exp17 R@(gold+1)", *(bits(d[f"hp_test|{k}"]) for k in g))

raw = {(z["model"], z["seed"]): z for z in map(json.loads, (EXP / "exp19_evidence_controls/results/raw.jsonl").open())}
test = json.loads((EXP / "exp19_evidence_controls/allocation.json").read_text())["test"]
ids, group = zip(*test)
group, hop = np.array(group), np.array([int(i[0]) for i in ids])


def get(m, key, f=lambda x: x):
    return np.mean([f(np.array(raw[m, s][key], float)) for s in (0, 1, 2)], 0)


def top5(x):
    return (x <= 5).astype(float)


g = [get("question_only", "iterative", top5), get("rank2", "iterative", top5), get("evidence", "iterative", top5), get("question_only", "oneshot", top5)]
summary("MuSiQue exp19 R@5, 3 seeds", *g, group)
for h in (2, 3):
    k = hop == h
    summary(f"  {h} hops", *(v[k] for v in g), np.unique(group[k], return_inverse=True)[1])

G = group.max() + 1
draw = np.random.default_rng(0).integers(0, G, (DRAWS, G))
n = np.bincount(group, minlength=G)[draw].sum(1)


def show(x):
    b = np.bincount(group, x, G)[draw].sum(1) / n
    return f"{100 * x.mean():+.1f} [{100 * np.percentile(b, 2.5):.1f}, {100 * np.percentile(b, 97.5):.1f}]"


print("Final support, exp19, 3 seeds")
c, e = {m: get(m, "final_correct") for m in ("question_only", "mismatched", "rank2", "evidence")}, {m: get(m, "final_empty") for m in ("question_only", "rank2", "evidence")}
for m in ("rank2", "evidence"):
    print(f"    {m}: correct - no prefix, same model {show(c[m] - e[m])} | correct - Sel-Question no prefix {show(c[m] - e['question_only'])} | correct - mismatched {show(c[m] - c['mismatched'])}")
print("    rank2 - evidence, correct passages", show(c["rank2"] - c["evidence"]), "| gain over no prefix", show((c["rank2"] - e["rank2"]) - (c["evidence"] - e["evidence"])))
f, r = ({k: get(m, k) for k in ("final_correct", "final_empty", "final_names")} for m in ("evidence", "rank2"))
print("Gain over no prefix, same model, by hops and seed (full | graft | graft - full)")
for h in (2, 3):
    k = hop == h
    gg = np.unique(group[k], return_inverse=True)[1]
    D = np.random.default_rng(0).integers(0, gg.max() + 1, (DRAWS, gg.max() + 1))
    nn = np.bincount(gg)

    def ci(x):
        b = np.bincount(gg, x)[D].sum(1) / nn[D].sum(1)
        return f"{100 * x.mean():+.1f} [{100 * np.percentile(b, 2.5):.1f}, {100 * np.percentile(b, 97.5):.1f}]"

    for key in ("final_correct", "final_names"):
        a, b = (f[key] - f["final_empty"])[k], (r[key] - r["final_empty"])[k]
        print(f"    {h} hops {key}: {ci(a)} | {ci(b)} | {ci(b - a)}")
for s in (0, 1, 2):
    a, b = ({key: np.mean(raw[m, s][key]) for key in ("final_correct", "final_empty", "final_names")} for m in ("evidence", "rank2"))
    print(f"    seed {s}: passages {100 * (a['final_correct'] - a['final_empty']):+.1f} | {100 * (b['final_correct'] - b['final_empty']):+.1f};",
          f"names {100 * (a['final_names'] - a['final_empty']):+.1f} | {100 * (b['final_names'] - b['final_empty']):+.1f}")
print("    names, all: full", show(f["final_names"] - f["final_empty"]), "| graft", show(r["final_names"] - r["final_empty"]))

# The same comparison on the separate questions of experiment 18 (491 two-hop questions, seed 0 refitted)
h = json.loads((EXP / "exp18_semantic_conditioning/results/hits.json").read_text())["hits"]
x = {m: np.unpackbits(np.frombuffer(bytes.fromhex(v), np.uint8))[: 6 * 491].reshape(6, 491).astype(float) for m, v in h.items()}
D = np.random.default_rng(0).integers(0, 491, (DRAWS, 491))
print("Experiment 18, correct predecessor minus no prefix")
gain = {m: v[0] - v[4] for m, v in x.items()}
for name, v in (*gain.items(), ("graft - full", gain["graft"] - gain["full"]), ("graft - full, correct predecessor only", x["graft"][0] - x["full"][0])):
    print(f"    {name}: {100 * v.mean():+.1f} [{100 * np.percentile(v[D].mean(1), 2.5):.1f}, {100 * np.percentile(v[D].mean(1), 97.5):.1f}]")


# Common scale: share of the change from the control to the full model, each measure in its own units
def share(k_c, k_g, k_f, take):
    c_, g_, f_ = (take(v) for v in (k_c, k_g, k_f))
    return (g_ - c_) / (f_ - c_)


B19 = lambda v: np.bincount(np.array(list(zip(*test))[1]), v)[draw].sum(1) / n  # noqa: E731
rows = {"recall@5, iterative": [get(m, "iterative", top5) for m in ("question_only", "rank2", "evidence")],
        "accuracy, correct passages": [c[m] for m in ("question_only", "rank2", "evidence")],
        "gain over own no prefix": [c[m] - e[m] for m in ("question_only", "rank2", "evidence")]}
print("Recovery on a common scale, exp19")
boots = {}
for k, v in rows.items():
    boots[k] = share(*v, B19)
    print(f"    {k}: {100 * share(*v, np.mean):.1f}% [{100 * np.percentile(boots[k], 2.5):.1f}, {100 * np.percentile(boots[k], 97.5):.1f}]")
z = boots["recall@5, iterative"] - boots["accuracy, correct passages"]
print(f"    recall minus accuracy: [{100 * np.percentile(z, 2.5):.1f}, {100 * np.percentile(z, 97.5):.1f}]")
v = [gain[m] for m in ("control", "graft", "full")]
b = share(*v, lambda x: x[D].mean(1))
print(f"Experiment 18, gain over own no prefix: {100 * share(*v, np.mean):.1f}% [{100 * np.percentile(b, 2.5):.1f}, {100 * np.percentile(b, 97.5):.1f}]")
