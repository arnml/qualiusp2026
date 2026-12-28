"""The 566 four-hop questions of exp13, their linked groups and their link to the fitting questions. No model output is used.

    python prepare.py ../exp08_musique/data/musique_ans_v1.0_dev.jsonl ../exp08_musique/data/musique_ans_v1.0_train.jsonl
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent


def allocate(dev, train):
    s = json.loads((EXP / "exp13_cascade/split_ids.json").read_bytes())
    source = dict([(i, "dev") for i in s["f4_dev"]] + [(i, "train") for i in s["f4_train"]])
    pool = json.loads((EXP / "exp12_matched_control/split_ids.json").read_bytes())["train"]
    fit = [pool[i] for i in np.random.default_rng(9).permutation(len(pool))[:1000]]  # as in exp19 prepare.py
    subs = {}
    for path in (dev, train):
        for line in open(path, encoding="utf8"):
            r = json.loads(line)
            subs[r["id"]] = [d["id"] for d in r["question_decomposition"]]
    fitted = {x for i in fit for x in subs[i]}
    assert not set(fit) & set(source) and all(len(subs[i]) == 4 for i in source)
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in source:  # questions that share a subquestion, directly or through others, form one group
        for y in subs[i][1:]:
            parent[find(y)] = find(subs[i][0])
    names = {}
    return [[i, names.setdefault(find(subs[i][0]), len(names)), source[i], int(bool(set(subs[i]) & fitted))] for i in source]


if __name__ == "__main__":
    rows = allocate(*sys.argv[1:3])
    size = Counter(g for _, g, _, _ in rows)
    print(len(rows), "questions", len(size), "groups, largest", sorted(size.values())[-5:], "| linked to fitting", Counter((s, l) for _, _, s, l in rows))
    (HERE / "allocation.json").write_text(json.dumps(dict(test=rows), indent=0) + "\n", encoding="utf8", newline="\n")
