"""Choose which question lends its earlier passages to which. Output donors.json is committed before training.

At each step t >= 1 this is a permutation of the questions that reach t, so the prefixes used in training are exactly
those of the 'evidence' selector. It minimizes the total squared difference in prefix length (WordPieces). A donor is
forbidden if its passages occur in the receiver's pool or mention the normalized title of one of the receiver's remaining supports. Aliases that differ from the title are not detected.
"""
import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp12_matched_control"))
from data import chain, paragraphs_of, query  # noqa: E402

ids = json.loads((HERE.parent / "exp12_matched_control/split_ids.json").read_bytes())["train"]
ids = [ids[i] for i in sorted(np.random.default_rng(9).permutation(len(ids))[:1000])]
want, by = set(ids), {}
for line in open(sys.argv[2], encoding="utf8"):  # streamed, the release is 240 MB
    if json.loads(line)["id"] in want:
        by[json.loads(line)["id"]] = json.loads(line)
rows = [by[i] for i in ids]


def norm(s):
    """Case, accents, punctuation, bracketed qualifiers and a leading article removed; padded so matches are whole words."""
    s = unicodedata.normalize("NFKD", re.sub(r"\([^)]*\)", " ", s).casefold())
    s = " ".join(re.findall(r"[^\W_]+", "".join(c for c in s if not unicodedata.combining(c))))
    return " " + re.sub(r"^(the|a|an) ", "", s) + " "


tok = Tokenizer.from_file(sys.argv[1])
tok.no_truncation()
info = [(*paragraphs_of(r), chain(r)) for r in rows]
steps, report = {}, {}
for t in range(1, 4):
    who = [q for q, x in enumerate(info) if len(x[2]) > t]
    given = {q: [info[q][1][i] for i in info[q][2][:t]] for q in who}
    text = {q: norm(" ".join(re.sub(r"[()]", " ", p) for p in given[q])) for q in who}
    parts = {q: set(given[q]) for q in who}
    size = np.array([len(tok.encode(query("", given[q]), add_special_tokens=False).ids) for q in who], float)
    cost = (size[:, None] - size[None]) ** 2
    for a, q in enumerate(who):
        pool, titles = set(info[q][1]), [norm(info[q][0][i]) for i in info[q][2][t:]]
        for b, o in enumerate(who):
            if a == b or not pool.isdisjoint(parts[o]) or any(z.strip() and z in text[o] for z in titles):
                cost[a, b] = 1e9
    x, y = linear_sum_assignment(cost)
    assert (cost[x, y] < 1e9).all() and sorted(y) == list(range(len(who)))
    gap = np.abs(size[x] - size[y])
    steps[t] = {str(who[a]): who[b] for a, b in zip(x, y)}
    # Audit: how often a prefix contains the receiver's previous answer, the name that would link it to the next step
    link = {q: norm(rows[q]["question_decomposition"][t - 1]["answer"]) for q in who}
    named = [np.mean([link[who[a]] in text[who[b]] for a, b in pairs]) for pairs in (zip(x, x), zip(x, y))]
    report[t] = dict(prefixes=len(who), mean_length=round(float(size.mean()), 1), mean_gap=round(float(gap.mean()), 2), max_gap=int(gap.max()),
                     previous_answer_in_correct=round(float(named[0]), 3), previous_answer_in_mismatched=round(float(named[1]), 3))
print(report)
(HERE / "donors.json").write_text(json.dumps(dict(report=report, steps=steps)) + "\n", newline="\n")
