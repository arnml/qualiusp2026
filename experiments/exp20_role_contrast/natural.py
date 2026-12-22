"""Natural test: unused MuSiQue steps whose correct earlier passages name a competing candidate. Metadata only, no scores."""
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def norm(s):
    s = unicodedata.normalize("NFKD", re.sub(r"\([^)]*\)", " ", s).casefold())
    s = " ".join(re.findall(r"[^\W_]+", "".join(c for c in s if not unicodedata.combining(c))))
    return " " + re.sub(r"^(the|a|an) ", "", s) + " "


def allocate(path):
    reserve = set(json.loads((HERE.parent / "exp19_evidence_controls/allocation.json").read_bytes())["reserve"])
    parent, steps = {}, []

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            x = parent[x]
        return x

    for line in open(path, encoding="utf8"):
        r = json.loads(line)
        if r["id"] not in reserve:
            continue
        P, D = r["paragraphs"], r["question_decomposition"]
        assert [p["idx"] for p in P] == list(range(20))
        for z in D[1:]:
            parent[find(z["id"])] = find(D[0]["id"])
        find(D[0]["id"])
        ch, title, q = [z["paragraph_support_idx"] for z in D], [norm(p["title"]) for p in P], norm(r["question"])
        for t in range(1, len(ch)):
            given = " ".join(norm(re.sub(r"[()]", " ", P[i]["title"] + " " + P[i]["paragraph_text"])) for i in ch[:t])
            named = {title[i] for i in range(20) if i not in ch[:t] and title[i].strip() and title[i] in given}
            target = title[ch[t]]
            if any(x != target and x not in q for x in named):
                steps.append([r["id"], t, "both" if target in named else "competitor_only", D[0]["id"]])
    roots = {k: i for i, k in enumerate(sorted({find(s[3]) for s in steps}))}
    return sorted([a, t, kind, roots[find(g)]] for a, t, kind, g in steps)


if __name__ == "__main__":
    z = allocate(sys.argv[1])
    g = Counter(s[3] for s in z)
    print(len(z), "steps", len({s[0] for s in z}), "questions", len(g), "groups, largest", max(g.values()), Counter(s[2] for s in z))
    (HERE / "natural.json").write_text(json.dumps(z) + "\n", encoding="utf8", newline="\n")
