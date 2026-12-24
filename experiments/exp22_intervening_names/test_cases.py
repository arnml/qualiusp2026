"""What do surface rules solve, and do synthetic outcomes get the right decision? No model."""
import json
import re
from pathlib import Path

import numpy as np

from cases import ARMS, FORMS, HELD_OUT, PATTERNS, check, test_items, training_items
from decide import RANKS, SEEDS, analyze

print("inputs", check())
items = test_items()
rng = np.random.default_rng(0)


def pick(rule, z, holder, text):
    """index of the person that the rule chooses"""
    names = [b.split(".")[0] for b in z["bios"]]
    verb, part = z["verb"]
    by = re.search(rf"\b{part} by ", text)
    at = by.end() if by else re.search(rf"\b{verb}\b", text).start()
    hits = sorted((h.start(), k) for k, n in enumerate(names) for h in re.finditer(re.escape(n), text))
    start = max(text.rfind(". ", 0, at) + 2, 0)
    end = text.find(".", at)
    inside = [k for p, k in hits if start <= p < end]
    clause = max(start, text.rfind(", and ", 0, at) + 6 if ", and " in text[:at] else 0, text.rfind("while ", 0, at) + 6 if "while " in text[:at] else 0)
    if rule == "oracle":
        return holder
    if rule == "first":
        return hits[0][1]
    if rule == "last":
        return hits[-1][1]
    if rule == "adjacent":  # just before an active verb, just after "by"
        return next(k for p, k in hits if p >= at) if by else [k for p, k in hits if p < at][-1]
    if rule == "nearest":
        return min(hits, key=lambda h: min(abs(h[0] - at), abs(h[0] + len(names[h[1]]) - at)))[1]
    if rule == "sentence_first":
        return inside[0]
    if rule == "sentence_last":
        return inside[-1]
    if rule == "opening":  # composite: the name that opens the sentence, if one does, or else the adjacent name
        opens = [k for p, k in hits if p == start]
        return opens[0] if opens else pick("adjacent", z, holder, text)
    if rule == "comma":  # composite: one name back if a comma separates the verb from the nearest name before it
        before = [(p, k) for p, k in hits if start <= p < at]
        if by or len(before) < 2:
            return pick("adjacent", z, holder, text)
        return before[-2][1] if "," in text[before[-1][0]:at] else before[-1][1]
    if rule == "clause_first":  # first name in the clause of the asked verb
        return next(k for p, k in hits if p >= clause)
    if rule == "second_before":  # skips one name before an active verb when there is one; after "by" takes the last name
        before = [k for p, k in hits if start <= p < at]
        return inside[-1] if by else before[-2] if len(before) > 1 else before[-1]


RULES = ("oracle", "first", "last", "nearest", "adjacent", "sentence_first", "sentence_last", "clause_first", "second_before", "opening", "comma")
M = {}
for r in RULES:
    M[r] = np.array([[1 if pick(r, z, h, t) == h else -1 for h, _, t in z["versions"]] for z in items], float)
    ok = (M[r].reshape(-1, 8) > 0).all(1)
    share = {p: ok[[z["pattern"] == p for z in items[::2]]].mean() for p in PATTERNS}
    train = {a: np.mean([pick(r, z, h, t) == h for z in training_items(a) for h, _, t in z["versions"]]) for a in ARMS}
    print(f"{r:15s}", {p: round(float(v), 2) for p, v in share.items()}, "right in training", {a: round(float(v), 2) for a, v in train.items()})
    pair = {c: float(share[f"{c}_between"] * share[f"{c}_beside"]) for c in FORMS}
    print(" " * 15, "both word orders", pair)
    # No single rule solves both orders of any construction. The composite rules fit all training passages and solve only "report"
    assert pair == {c: float(r == "oracle" or (r in ("opening", "comma") and c == "report")) for c in FORMS}, r


def fake(iv, ad):
    """iv, ad: probability of a solved case by pattern. Cases of one construction are solved together."""
    raw = {}
    draw = lambda prob: np.repeat([u < prob(z["pattern"]) for z, u in zip(items[::2], np.tile(rng.random(400), len(PATTERNS)))], 2)
    held = [i for i, z in enumerate(items) if z["pattern"] in HELD_OUT]
    for s in SEEDS:
        for m, prob in (("intervening", iv), ("adjacent", ad)):
            raw[m, s] = dict(margins=np.repeat(np.where(draw(prob), 1.0, -1.0)[:, None], 4, 1).tolist(), natural=rng.integers(0, 2, 301).tolist(), recall_worst=rng.integers(1, 9, 526).tolist())
        for r in RANKS:
            raw[f"graft_r{r}", s] = dict(held_margins=[raw["intervening", s]["margins"][i] for i in held])
            raw[f"random_r{r}", s] = dict(held_margins=[[-1.0] * 4 for _ in held])
    return analyze(raw)


a = fake(lambda p: 0.9, lambda p: 0.1)
assert a["conclusion"] == "all three constructions" and a["rank"]["graft_r1"] == 1 and a["rank"]["random_r1"] == 0
b = fake(lambda p: 0.0 if p == "possessive_between" else 0.9, lambda p: 0.1)  # one word order alone is not enough
assert not b["constructions"]["possessive"]["taught"] and b["constructions"]["possessive"]["level"]["decision"] == "mostly not solved" and b["constructions"]["relative"]["taught"]
c = fake(lambda p: 0.05, lambda p: 0.03)
assert c["conclusion"] == "no useful gain" and "rank" not in c
print("synthetic checks passed")
