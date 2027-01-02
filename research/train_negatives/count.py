"""PLAN.md of research/train_negatives: shares by arm. usage: python count.py train_negs_key.json OUT_DIR  (labels in OUT_DIR)"""
import json, sys, collections
import numpy as np
key = json.load(open(sys.argv[1])); out = sys.argv[2]
first = {r["n"]: r for r in map(json.loads, open(out + "/labels.jsonl"))}
second = {r["n"]: r for r in map(json.loads, open(out + "/second.jsonl"))}
assert sorted(first) == [k["n"] for k in key]
res = {}
def flags(k):
    r = first[k["n"]]
    wrong = r["label"] == "S" and max(r["steps"]) >= k["step"]
    return dict(S=r["label"] == "S", U=r["label"] == "U", wrong=wrong, earlier_only=r["label"] == "S" and not wrong)
qs = sorted({k["question_index"] for k in key})
rng = np.random.default_rng(20270102)
draws = rng.integers(0, len(qs), (10000, len(qs)))
counts = np.stack([np.bincount(d, minlength=len(qs)) for d in draws]).astype(float)
at = {q: i for i, q in enumerate(qs)}
tot = {}
for arm in ("decoy", "hard"):
    items = [k for k in key if k["arm"] == arm]
    size = np.zeros(len(qs)); tot[arm] = {}
    for k in items:
        size[at[k["question_index"]]] += 1
    res[arm] = dict(n=len(items), questions=int((size > 0).sum()))
    for f in ("S", "U", "wrong", "earlier_only"):
        v = np.zeros(len(qs))
        for k in items:
            v[at[k["question_index"]]] += flags(k)[f]
        tot[arm][f] = (v, size)
        res[arm][f] = dict(count=int(v.sum()), share=float(v.sum() / size.sum()), ci=[float(x) for x in np.percentile(counts @ v / (counts @ size), [2.5, 97.5])])
res["decoy_minus_hard"] = {}
for f in ("S", "U", "wrong", "earlier_only"):
    (a, n), (b, m) = tot["decoy"][f], tot["hard"][f]
    d = counts @ a / (counts @ n) - counts @ b / (counts @ m)
    res["decoy_minus_hard"][f] = dict(mean=float(a.sum() / n.sum() - b.sum() / m.sum()), ci=[float(x) for x in np.percentile(d, [2.5, 97.5])])
pairs = [(first[n]["label"], second[n]["label"]) for n in second]
po = sum(a == b for a, b in pairs) / len(pairs)
pa, pb = collections.Counter(a for a, _ in pairs), collections.Counter(b for _, b in pairs)
pe = sum(pa[x] * pb[x] for x in "SUN") / len(pairs) ** 2
res["agreement"] = dict(n=len(pairs), equal=int(round(po * len(pairs))), kappa=round((po - pe) / (1 - pe), 3),
                        S_against_rest_equal=sum((a == "S") == (b == "S") for a, b in pairs))
json.dump(res, open(out + "/counts.json", "w"), indent=1)
print(json.dumps(res, indent=1))
