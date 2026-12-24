"""Exploratory, written after the registered results: does the role-contrast model follow a word-order shortcut?

python shortcut.py > results/shortcut.txt

Rule 'adjacent': the person is the name just before the asked active verb, or the name just after '<verb> by'.
It is right in every pattern except the appositive, where the friend's name stands before the verb.
"""
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import t as student

from items import PATTERNS, TEST, UNSEEN, parse, test_items

HERE = Path(__file__).resolve().parent
raw = {(z["model"], z["seed"]): z for z in map(json.loads, open(HERE / "results/raw.jsonl"))}
items = test_items()
forms = {r[0]: r for t in TEST + __import__("items").TRAIN for r in parse(t)[1]}


def adjacent(z):
    """for each version, +1 if the rule picks the right person and -1 if not"""
    out, verb = [], z["question"].split(" who ")[1].split()[0]
    names = [b.split(".")[0] for b in z["bios"]]
    for holder, _, text in z["versions"]:
        by = re.search(rf"\b{forms[verb][1]} by ", text)
        if by:
            pick = min(range(2), key=lambda k: p if (p := text.find(names[k], by.end())) >= 0 else 10**6)
        else:
            v = re.search(rf"\b{verb}\b", text).start()
            pick = max(range(2), key=lambda k: text.rfind(names[k], 0, v))
        out.append(1 if pick == holder else -1)
    return out


R = np.array([adjacent(z) for z in items])
pat, spl, rel = (np.array([z[k] for z in items]) for k in ("pattern", "split", "rel"))


def tci(v):
    h = student.ppf(0.975, len(v) - 1) * np.std(v, ddof=1) / len(v) ** 0.5
    return f"{100 * np.mean(v):5.1f} [{100 * (np.mean(v) - h):.1f}, {100 * (np.mean(v) + h):.1f}]"


print("unseen relations: comparisons won, and agreement with the adjacent-name rule (%)")
for m, seeds in (("role_contrast", range(5)), ("name_sufficient", range(5)), ("ordinary", range(5)), ("public_568M", (0,))):
    M = np.array([raw[m, s]["margins"] for s in seeds])
    for p in PATTERNS:
        k = (spl == "test") & (pat == p)
        won = np.array([(M[:, k & (rel == r)] > 0).mean() for r in range(40)])
        agree = np.array([((M[:, k & (rel == r)] > 0) == (R[k & (rel == r)] > 0)).mean() for r in range(40)])
        print(f"{m:16s} {p:12s} won {tci(won)}  agree {tci(agree)}  rule right {100 * (R[k] > 0).mean():.0f}")
k = (spl == "test") & (pat == "appositive")
print("role_contrast, appositive, comparisons won by seed", [round(100 * float((np.array(raw["role_contrast", s]["margins"])[k] > 0).mean()), 1) for s in range(5)])
print("all eight wrong, by seed (cases, %)", [round(100 * float((np.array(raw["role_contrast", s]["margins"])[k].reshape(-1, 8) < 0).all(1).mean()), 1) for s in range(5)])
hard = [z for z in items if z["split"] == "test" and z["pattern"] in UNSEEN]
hp = np.array([z["pattern"] for z in hard])
for r in (1, 2, 4, 8, 16, 32):
    H = np.array([raw[f"graft_r{r}", s]["hard_margins"] for s in range(5)])
    print("graft rank", r, "cases solved", {p: round(100 * float((H[:, hp == p].reshape(5, -1, 8) > 0).all(2).mean()), 1) for p in UNSEEN})
