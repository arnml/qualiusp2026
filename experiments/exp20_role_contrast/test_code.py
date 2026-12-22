"""Do simple scorers get the verdict they deserve? Synthetic, no model."""
import json
import re
from pathlib import Path

import numpy as np

from analyze import RANKS, SEEDS, analyze
from items import TEST, TRAIN, UNSEEN, check, parse, test_items

check()
items = test_items()
HERE = Path(__file__).resolve().parent
steps = json.loads((HERE / "natural.json").read_bytes())
n19 = len(json.loads((HERE.parent / "exp19_evidence_controls/allocation.json").read_bytes())["test"])
rng = np.random.default_rng(0)
PARTICIPLE = {v: p for t in TRAIN + TEST for v, p in parse(t)[1]}
hard = [i for i, z in enumerate(items) if z["split"] == "test" and z["pattern"] in UNSEEN]


def rule(name):
    """margins of rules that never look at the grammar"""
    out = []
    for z in items:
        verb, m = z["question"].split("person who ")[1].split()[0], []
        forms = {verb, PARTICIPLE[verb]}
        for holder, _, text in z["versions"]:
            people = [b.split(".")[0] for b in z["bios"]]
            pos = [text.index(p) for p in people]
            if name == "oracle":
                s = [holder == 0, holder == 1]
            elif name == "asked_verb_1":  # prefers one verb whatever the question asks
                s = [holder == z["draw"] % 2, holder != z["draw"] % 2]
            elif name == "sentence_first":  # first name in the sentence of the asked verb
                part = next(p for p in text.split(". ")[2:] if forms & set(p.replace(".", " ").replace(",", " ").split()))
                s = [-(part.find(p) % 1000) for p in people]
            elif name == "first":
                s = [-pos[0], -pos[1]]
            elif name == "last":
                s = pos
            else:  # distance from the asked verb to the nearest edge of each name
                v = min(re.search(rf"\b{w}\b", text).start() for w in forms if re.search(rf"\b{w}\b", text))
                s = [-min(min(abs(v - h.start()), abs(v - h.end())) for h in re.finditer(q, text)) for q in people]
            m.append(float(s[holder]) - float(s[1 - holder]))
        out.append(m)
    return out


R = {k: rule(k) for k in ("oracle", "first", "last", "nearest", "sentence_first", "asked_verb_1")}
for k in R:
    j = (np.array(R[k]).reshape(-1, 8) > 0).all(1)
    solved = {p: j[[z["pattern"] == p for z in items[::2]]] for p in ("active", "passive", *UNSEEN)}
    both = solved["appositive"] & solved["fronted"]
    print(k, {p: round(float(v.mean()), 2) for p, v in solved.items()}, "both traps", both.mean())
    assert both.all() if k == "oracle" else not both.any()
assert (np.array(R["oracle"]) > 0).all()
assert not (np.array(R["first"]) > 0).all(1).any() and not (np.array(R["last"]) > 0).all(1).any()


def fake(rc, nat_gain=0.0, harm=0.0):
    raw, u, w = {}, rng.random(len(steps)), rng.random(n19)
    for m, s in [("hotpot_start", 0), *[(a, s) for a in ("ordinary", "name_sufficient", "role_contrast") for s in SEEDS]]:
        top = m == "role_contrast"
        mg = np.where(np.repeat(rng.random((len(items) // 2, 1)), 2, 0) < (rc if top else 0.0), np.array(R["oracle"]), np.array(R["first"]))
        raw[m, s] = dict(margins=mg.tolist(), natural=(u < 0.5 + nat_gain * top).astype(int).tolist(), natural_empty=(u < 0.5).astype(int).tolist(),
                         recall_worst=np.where(w < 0.8 - harm * top, 4, 9).tolist())
    for r in RANKS:
        for s in SEEDS:
            raw[f"graft_r{r}", s] = dict(hard_margins=[raw["role_contrast" if r >= 4 else "name_sufficient", s]["margins"][i] for i in hard], natural=raw["role_contrast", s]["natural"])
            raw[f"random_r{r}", s] = dict(hard_margins=[raw["name_sufficient", s]["margins"][i] for i in hard], natural=None)
    return analyze(raw)


a = fake(0.6, 0.15)
assert a["primary"]["relation"]["decision"] == "supported" and a["primary"]["relation"]["reading"] == "relation"
assert a["primary"]["natural"]["decision"] == "supported" and a["primary"]["no_harm"]["decision"] == "no harm beyond 3 points"
assert a["rank"]["graft_r4"]["share"] == 1 and a["rank"]["graft_r2"]["share"] == 0
b = fake(0.0, 0.0, 0.15)
assert b["primary"]["relation"]["decision"] == "rejected" and b["primary"]["natural"]["decision"].startswith("rejected") and b["primary"]["no_harm"]["decision"] == "harm"
assert fake(0.04)["primary"]["relation"]["decision"] == "supported, below 10 points"
c = fake(0.04)["primary"]
assert c["relation"]["supported"] and "exploratory" not in c["natural"]["decision"]
print("synthetic checks passed")
