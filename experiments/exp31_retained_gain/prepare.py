"""Fix the evaluation questions from question metadata only. Writes allocation.json.

Excluded: every question named in the files of the experiments that fitted these selectors or showed the pattern under
test (18 to 21, 23, 25 to 27, 29), and every question sharing a subquestion with the 1,000 fitting questions or with the
questions of exp19 and exp21, where the pattern was found. Earlier experiments with other selectors are not excluded:
together they name the whole training file.
"""
import collections
import hashlib
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
N, PER_GROUP = 1200, 10  # N is a ceiling; fewer questions qualify


def main():
    read = lambda name: json.loads((EXP / name).read_bytes())
    rows = [json.loads(x) for x in (EXP / "exp08_musique/data/musique_ans_v1.0_train.jsonl").open(encoding="utf8")]
    by = {r["id"]: r for r in rows}
    atoms = lambda r: {z["id"] for z in r["question_decomposition"]}
    pattern = re.compile(r"[234]hop\d?__\d+(?:_\d+)*")
    named = set()
    for f in sorted(EXP.glob("exp*/**/*.json*")):
        if re.match(r"exp(18|19|20|21|23|25|26|27|29)_", f.relative_to(EXP).parts[0]) and ".venv" not in f.parts:
            named |= set(pattern.findall(f.read_text(encoding="utf8")))
    pool = read("exp12_matched_control/split_ids.json")["train"]
    seen = [pool[i] for i in np.random.default_rng(9).permutation(len(pool))[:1000]]
    seen += [i for i, _ in read("exp19_evidence_controls/allocation.json")["test"]]
    seen += [i for i, _ in read("exp21_benefit_by_rank/allocation.json")["test"]]
    taken = set().union(*(atoms(by[i]) for i in seen))
    # no supporting passage and no (subquestion, answer) pair of those questions either, under any identifier
    norm = lambda s: " ".join(re.sub(r"[^a-z0-9#]+", " ", s.lower()).split())
    golds = lambda r: {norm(p["paragraph_text"]) for p in r["paragraphs"] if p["is_supporting"]}
    pairs = lambda r: {(norm(z["question"]), norm(z["answer"])) for z in r["question_decomposition"]}
    seen_golds = set().union(*(golds(by[i]) for i in seen))
    seen_pairs = set().union(*(pairs(by[i]) for i in seen))
    free = sorted((r for r in rows if r["id"] not in named and len(r["paragraphs"]) == 20 and not atoms(r) & taken
                   and not golds(r) & seen_golds and not pairs(r) & seen_pairs
                   and len({z["paragraph_support_idx"] for z in r["question_decomposition"]}) == len(r["question_decomposition"])),
                  key=lambda r: hashlib.sha256(("exp31:" + r["id"]).encode()).hexdigest())

    # linked groups: questions sharing a subquestion, transitively
    parent = {}

    def root(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for r in rows:  # links through any question of the file count
        first, *rest = sorted(atoms(r))
        for a in rest:
            parent[root(a)] = root(first)
    group_of = lambda r: root(min(atoms(r)))
    count, kept = collections.Counter(), []
    # every three- and four-hop question first, then two-hop questions in hash order
    for r in sorted(free, key=lambda r: len(r["question_decomposition"]) == 2):
        if len(kept) < N and count[group_of(r)] < PER_GROUP:
            count[group_of(r)] += 1
            kept.append(r)
    names = {g: i for i, g in enumerate(dict.fromkeys(map(group_of, kept)))}
    test = [[r["id"], names[group_of(r)]] for r in kept]
    (HERE / "allocation.json").write_text(json.dumps(dict(test=test)) + "\n", newline="\n")
    print("free", len(free), "kept", len(kept), "groups", len(names),
          dict(collections.Counter(len(r["question_decomposition"]) for r in kept)))


if __name__ == "__main__":
    main()
