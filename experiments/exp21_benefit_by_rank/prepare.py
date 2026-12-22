"""Allocate questions never scored by any model: the exp19 reserve without the exp20 questions. No model output is used."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
MAX_GROUP = 5  # more questions of the same linked group would add little precision and use up the reserve


def allocate(path):
    reserve = set(json.loads((EXP / "exp19_evidence_controls/allocation.json").read_bytes())["reserve"])
    exp20 = {s[0] for s in json.loads((EXP / "exp20_role_contrast/natural.json").read_bytes())}
    subs = {}
    for line in open(path, encoding="utf8"):
        r = json.loads(line)
        if r["id"] in reserve:
            subs[r["id"]] = [d["id"] for d in r["question_decomposition"]]
    assert set(subs) == reserve and exp20 <= reserve
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            x = parent[x]
        return x

    for z in subs.values():  # questions that share a subquestion, directly or through others, form one group
        for y in z[1:]:
            parent[find(y)] = find(z[0])
    group = {i: find(z[0]) for i, z in subs.items()}
    order = sorted((i for i in subs if i not in exp20 and len(subs[i]) in (2, 3)), key=lambda i: hashlib.sha256(("exp21:" + i).encode()).hexdigest())
    test, used = [], Counter()
    for i in order:
        used[group[i]] += 1
        if used[group[i]] <= MAX_GROUP:
            test.append(i)
    names = {g: k for k, g in enumerate(sorted({group[i] for i in test}))}
    return dict(test=[[i, names[group[i]]] for i in sorted(test)], reserve=sorted(reserve - exp20 - set(test)))


if __name__ == "__main__":
    a = allocate(sys.argv[1])
    size = Counter(g for _, g in a["test"])
    print(len(a["test"]), "questions", Counter(i[0] for i, _ in a["test"]), len(size), "groups, largest", sorted(size.values())[-5:], "| left", Counter(i[0] for i in a["reserve"]))
    (HERE / "allocation.json").write_text(json.dumps(a, indent=0) + "\n", encoding="utf8", newline="\n")
