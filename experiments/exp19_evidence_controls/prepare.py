"""Allocate unused MuSiQue questions (no model output used) and reserve the remainder."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PER_HOP = 300
MAX_GROUP = 5  # larger linked groups stay in the reserve, so no topic dominates the bootstrap


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def used_ids():
    old = set()
    for i in range(8, 16):
        for v in json.loads(next(EXP.glob(f"exp{i:02}_*/split_ids.json")).read_bytes()).values():
            old |= set(v)
    return old | {r[0] for r in json.loads((EXP / "exp18_semantic_conditioning/manifest.json").read_bytes())["rows"]}


def allocate(path):
    rows = [json.loads(x) for x in open(path, encoding="utf8")]
    by = {r["id"]: r for r in rows}
    train = json.loads((EXP / "exp12_matched_control/split_ids.json").read_bytes())["train"]
    fit = [by[train[i]] for i in np.random.default_rng(9).permutation(len(train))[:1000]]
    atoms = {d["id"] for r in fit for d in r["question_decomposition"]}
    old = used_ids()
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    ok, counts = [], Counter()
    for r in rows:
        d = r["question_decomposition"]
        if r["id"] in old:
            continue
        counts[f"unused_{len(d)}hop"] += 1
        if {z["id"] for z in d} & atoms or len({z["paragraph_support_idx"] for z in d}) != len(d) or len(r["paragraphs"]) != 20:
            continue
        counts[f"eligible_{len(d)}hop"] += 1
        ok.append(r)
        for z in d[1:]:
            parent[find(z["id"])] = find(d[0]["id"])
    group = {r["id"]: str(find(r["question_decomposition"][0]["id"])) for r in ok}
    # Whole groups of questions linked by shared subquestions go to one side.
    members = {}
    for r in ok:
        members.setdefault(group[r["id"]], []).append(r)
    test, reserve, n = [], [], Counter()
    for g in sorted(members, key=lambda g: digest("exp19:" + min(r["id"] for r in members[g]))):
        here = Counter(len(r["question_decomposition"]) for r in members[g])
        if len(members[g]) <= MAX_GROUP and all(h in (2, 3) for h in here) and all(n[h] + c <= PER_HOP for h, c in here.items()):
            n.update(here)
            test += [(r["id"], g) for r in members[g]]
        else:
            reserve += [r["id"] for r in members[g]]
    hop = {r["id"]: len(r["question_decomposition"]) for r in ok}
    counts.update({f"test_{h}hop": c for h, c in n.items()})
    for i in reserve:
        counts[f"reserve_{hop[i]}hop"] += 1
    names = {g: k for k, g in enumerate(sorted({g for _, g in test}))}
    counts["test_groups"] = len(names)
    return dict(counts=dict(sorted(counts.items())), test=[[i, names[g]] for i, g in sorted(test)], reserve=sorted(reserve))


if __name__ == "__main__":
    a = allocate(sys.argv[1])
    print(a["counts"], Counter(Counter(g for _, g in a["test"]).values()))
    (HERE / "allocation.json").write_text(json.dumps(a, indent=0) + "\n", encoding="utf8", newline="\n")
