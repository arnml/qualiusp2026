"""Fix the held-out questions from question metadata only. Writes heldout.json.

The questions with two supports of the official MuSiQue-Ans development set. Checks that none shares a subquestion, a
(subquestion, answer) pair or a supporting passage with the fitting questions or with the selection questions, and
drops the questions with a supporting passage among any passage, distractors included, of those, or without 20 paragraphs.
"""
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent


def main():
    read = lambda name: json.loads((EXP / name).read_bytes())
    data = lambda s: [json.loads(x) for x in (EXP / f"exp08_musique/data/musique_ans_v1.0_{s}.jsonl").open(encoding="utf8")]
    by = {r["id"]: r for r in data("train")}
    atoms = lambda r: {z["id"] for z in r["question_decomposition"]}
    norm = lambda s: " ".join(re.sub(r"[^a-z0-9#]+", " ", s.lower()).split())
    golds = lambda r: {norm(p["paragraph_text"]) for p in r["paragraphs"] if p["is_supporting"]}
    pairs = lambda r: {(norm(z["question"]), norm(z["answer"])) for z in r["question_decomposition"]}
    pool = read("exp12_matched_control/split_ids.json")["train"]
    used = [by[pool[i]] for i in np.random.default_rng(9).permutation(len(pool))[:1000]]
    used += [by[i] for i in read("exp32_direct_lowrank/dev.json")["dev"]]
    shown = {norm(p["paragraph_text"]) for r in used for p in r["paragraphs"]}  # supports and distractors
    two = [r for r in data("dev") if len(r["question_decomposition"]) == 2]
    held = [r for r in two if not golds(r) & shown and len(r["paragraphs"]) == 20]  # exp32 scores 20
    for of in (atoms, golds, pairs):
        assert not set().union(*map(of, used)) & set().union(*map(of, held))
    parent = {}

    def root(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for r in held:  # linked groups among the held-out questions, for the bootstrap
        first, *rest = sorted(atoms(r))
        for a in rest:
            parent[root(a)] = root(first)
    kept = [[r["id"], root(min(atoms(r)))] for r in held]
    (HERE / "heldout.json").write_text(json.dumps(dict(heldout=kept)) + "\n", newline="\n")
    print("two supports", len(two), "kept", len(kept), "groups", len({g for _, g in kept}))


if __name__ == "__main__":
    main()
