"""Fix the questions for choosing the learning rate, from question metadata only. Writes dev.json.

From the exp21 allocation: none may share a linked group (questions sharing subquestions, transitively), a
(subquestion, answer) pair or a supporting passage with the fitting questions or with the scored questions of exp31.
At most 10 per group, 200 in hash order.
"""
import collections
import hashlib
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
N, PER_GROUP = 200, 10


def main():
    read = lambda name: json.loads((EXP / name).read_bytes())
    rows = [json.loads(x) for x in (EXP / "exp08_musique/data/musique_ans_v1.0_train.jsonl").open(encoding="utf8")]
    by = {r["id"]: r for r in rows}
    atoms = lambda r: {z["id"] for z in r["question_decomposition"]}
    norm = lambda s: " ".join(re.sub(r"[^a-z0-9#]+", " ", s.lower()).split())
    golds = lambda r: {norm(p["paragraph_text"]) for p in r["paragraphs"] if p["is_supporting"]}
    pairs = lambda r: {(norm(z["question"]), norm(z["answer"])) for z in r["question_decomposition"]}
    parent = {}

    def root(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for r in rows:
        first, *rest = sorted(atoms(r))
        for a in rest:
            parent[root(a)] = root(first)
    group = lambda r: root(min(atoms(r)))
    pool = read("exp12_matched_control/split_ids.json")["train"]
    used = [by[pool[i]] for i in np.random.default_rng(9).permutation(len(pool))[:1000]]
    used += [by[i] for i, _ in read("exp31_retained_gain/allocation.json")["test"]]
    groups = {group(r) for r in used}
    seen_golds = set().union(*map(golds, used))
    seen_pairs = set().union(*map(pairs, used))
    free = sorted((by[i] for i, _ in read("exp21_benefit_by_rank/allocation.json")["test"]
                   if group(by[i]) not in groups and not golds(by[i]) & seen_golds and not pairs(by[i]) & seen_pairs),
                  key=lambda r: hashlib.sha256(("exp32:" + r["id"]).encode()).hexdigest())
    count, kept = collections.Counter(), []
    for r in free:
        if len(kept) < N and count[group(r)] < PER_GROUP:
            count[group(r)] += 1
            kept.append(r["id"])
    (HERE / "dev.json").write_text(json.dumps(dict(dev=kept)) + "\n", newline="\n")
    print("free", len(free), "kept", len(kept), "groups", len(count),
          dict(collections.Counter(int(i[0]) for i in kept)))


if __name__ == "__main__":
    main()
