"""Training pairs and test cases for experiment 22. People, wording and training relations come from experiment 20.

Both arms see the same questions, people, relations, candidates and words. In 960 of 2,560 passages the word order differs:
adjacent      "After meeting B, A founded X."     the right name always stands next to the asked verb
intervening   "A, after meeting B, founded X."    in half of the passages with such a phrase the other name stands between
"""
import hashlib
import json
import random
import re
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "exp20_role_contrast"))
from items import ASK, CITY, FIRST, LAST, PATTERNS as OLD, TEST as USED, THING, TRAIN, parse  # noqa: E402

# thing | verb 1, participle | verb 2, participle. No verb or thing occurs in experiment 20.
TEST = """a bakery|franchised,franchised|bankrupted,bankrupted
a diamond|polished,polished|pawned,pawned
a manuscript|annotated,annotated|burned,burned
a telescope|assembled,assembled|calibrated,calibrated
a theatre|refurbished,refurbished|picketed,picketed
a ferry|chartered,chartered|scrapped,scrapped
a doctoral thesis|supervised,supervised|plagiarized,plagiarized
a cave|excavated,excavated|sealed,sealed
a portrait|framed,framed|slashed,slashed
a wedding dress|sewed,sewn|embroidered,embroidered
a rocket|fuelled,fuelled|detonated,detonated
an orchard|pruned,pruned|harvested,harvested
a tunnel|drilled,drilled|ventilated,ventilated
a carnival|televised,televised|cancelled,cancelled
a marble fountain|sculpted,sculpted|relocated,relocated
a bank|nationalized,nationalized|defrauded,defrauded
a website|redesigned,redesigned|blocked,blocked
an atlas|revised,revised|indexed,indexed
a stable|expanded,expanded|mortgaged,mortgaged
a tax law|enacted,enacted|repealed,repealed
a prison|fumigated,fumigated|stormed,stormed
a canoe|paddled,paddled|varnished,varnished
a speech|delivered,delivered|interrupted,interrupted
a board game|devised,devised|licensed,licensed
a cake recipe|perfected,perfected|leaked,leaked
a pine forest|logged,logged|reforested,reforested
a robot|wired,wired|reprogrammed,reprogrammed
a musical|rehearsed,rehearsed|parodied,parodied
a news agency|privatized,privatized|acquired,acquired
a cargo plane|landed,landed|hijacked,hijacked
a tram line|extended,extended|electrified,electrified
a postage stamp|engraved,engraved|counterfeited,counterfeited
a church bell|rang,rung|forged,forged
a trophy|donated,donated|misplaced,misplaced
a bank vault|unlocked,unlocked|reinforced,reinforced
a beach resort|advertised,advertised|quarantined,quarantined
a scientific journal|digitized,digitized|archived,archived
a wine cellar|stocked,stocked|ransacked,ransacked
a mountain hut|furnished,furnished|torched,torched
a zoo|modernized,modernized|bulldozed,bulldozed""".splitlines()

# Training phrases that name the other person. Each occurs before the right name and between it and the verb.
CUES = ("after meeting {o}", "a friend of {o}", "inspired by {o}", "unlike {o}", "a neighbour of {o}", "a student of {o}")
ARMS = ("adjacent", "intervening")


def two(f):
    """both orders of the two sentences"""
    return lambda x, a, va, pa, o, vo, po: (f"{f(x, a, va, pa, o)} {f(x, o, vo, po, a)}", f"{f(x, o, vo, po, a)} {f(x, a, va, pa, o)}")


def cue(k, between):
    c = CUES[k]
    if between:
        return two(lambda x, a, v, p, o: f"{a}, {c.format(o=o)}, {v} {x}.")
    return two(lambda x, a, v, p, o: f"{c[0].upper()}{c[1:].format(o=o)}, {a} {v} {x}.")


# Constructions absent from training. The two forms of each use the same words, and the cue words never tell who is right.
FORMS = {
    "report": (two(lambda x, a, v, p, o: f"{a}, according to {o}, {v} {x}."), two(lambda x, a, v, p, o: f"According to {o}, {a} {v} {x}.")),
    "relative": (two(lambda x, a, v, p, o: f"{a}, who once met {o}, {v} {x}."), two(lambda x, a, v, p, o: f"{o} once met {a}, who {v} {x}.")),
    "possessive": (two(lambda x, a, v, p, o: f"{x} was {p} by {o}'s rival {a}."), two(lambda x, a, v, p, o: f"{x} was {p} by {a}, {o}'s rival.")),
}
HELD_OUT = {f"{c}_{n}": f for c, fs in FORMS.items() for n, f in zip(("between", "beside"), fs)}
PATTERNS = {k: OLD[k] for k in ("active", "passive", "appositive", "fronted")} | HELD_OUT
DRAWS = 16


def train_pattern(arm, rel, draw):
    """Of eight draw pairs, one active, one passive and six with a phrase. The arms differ only in where the phrase stands."""
    j = draw // 2
    if j < 2:
        return OLD[("active", "passive")[j]]
    return cue(j - 2, arm == "intervening" and (j + rel) % 2 == 0)


def item(split, rel, draw, pattern):
    """As in experiment 20: draws 2k and 2k+1 share people and thing and ask for the two verbs of the same passages."""
    thing, roles = parse((TRAIN if split == "train" else TEST)[rel])
    rng = random.Random(f"exp22:{split}:{rel}:{draw // 2}")
    people = [f"{f} {l}" for f, l in zip(rng.sample(FIRST, 2), rng.sample(LAST, 2))]
    x, cities = rng.choice(THING), rng.sample(CITY, 2)
    asked, other = roles[draw % 2], roles[1 - draw % 2]
    versions = []
    for holder in (0, 1):
        a, o = people[holder], people[1 - holder]
        versions += [(holder, k, f"{x}. {x} is {thing}. {s}") for k, s in enumerate(pattern(x, a, *asked, o, *other))]
    return dict(question=ASK[split].format(v=asked[0], x=x), versions=versions, verb=asked,
                bios=[f"{p}. {p} was born in {c} and later moved abroad." for p, c in zip(people, cities)])


def training_items(arm):
    return [item("train", rel, d, train_pattern(arm, rel, d)) for rel in range(len(TRAIN)) for d in range(DRAWS)]


def training_pairs(arm):
    """(earlier passage, question, right biography, wrong biography). The wrong one is always the other person named."""
    return [(text, z["question"], z["bios"][holder], z["bios"][1 - holder]) for z in training_items(arm) for holder, _, text in z["versions"]]


def words(s):
    return sorted(re.findall(r"[\w']+", s.lower().replace("'s", " 's")))


def test_items(draws=20):
    return [dict(item("test", rel, d, PATTERNS[p]), pattern=p, rel=rel, draw=d) for p in PATTERNS for rel in range(len(TEST)) for d in range(draws)]


def check():
    verbs = [{w for t in ts for r in parse(t)[1] for w in r} for ts in (TRAIN, USED, TEST)]
    assert not verbs[2] & (verbs[0] | verbs[1]), verbs[2] & (verbs[0] | verbs[1])
    assert len({parse(t)[0] for t in TRAIN + USED + TEST}) == 120 and len({r[0] for t in TEST for r in parse(t)[1]}) == 80
    a, b = (training_pairs(k) for k in ARMS)
    assert len(a) == len(b) == 2560 and [r[1:] for r in a] == [r[1:] for r in b]
    assert sum(x[0] != y[0] for x, y in zip(a, b)) == 960 and all(words(x[0]) == words(y[0]) for x, y in zip(a, b))  # other order, same words
    assert all(r[k].split(".")[0] in r[0] for r in a + b for k in (2, 3))  # both candidates are named
    t = test_items(2)
    for z in t:
        assert len({tuple(words(v[2])) for v in z["versions"]}) == 1, z["pattern"]  # all four versions have the same words
    for z, y in zip(t[::2], t[1::2]):
        assert z["bios"] == y["bios"] and {(1 - h, s) for h, _, s in z["versions"]} == {(h, s) for h, _, s in y["versions"]}
    text = {(z["pattern"], z["rel"], z["draw"]): z["versions"] for z in t}
    for c in FORMS:
        for rel in range(len(TEST)):
            assert words(text[f"{c}_between", rel, 0][0][2]) == words(text[f"{c}_beside", rel, 0][0][2])
    return hashlib.sha256(json.dumps([a, b, test_items()]).encode()).hexdigest()


if __name__ == "__main__":
    print(check(), len(training_pairs("adjacent")), len(test_items()))
    for p in PATTERNS:
        z = item("test", 0, 0, PATTERNS[p])
        print(p, z["question"], *[v[2] for v in z["versions"][:2]], sep="\n  ")
