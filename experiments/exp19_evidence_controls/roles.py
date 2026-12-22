"""Role-reversal items: the same two people, the same words, exchanged roles.

Each item crosses role (who holds the asked role) with mention order. The two biographies never change.
Any scorer that sees only the words, or always prefers the first or the last name, is right exactly half the time.
"""
import hashlib
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
DRAWS = 20
# entity noun | asked role, sentence | other role, sentence | question noun sharing the verb/noun | paraphrased question noun
FAMILIES = [
    ("a software company", "{p} founded {x} in 1987.", "{p} audited {x} in 1994.", "the person who founded {x}", "the original creator of {x}"),
    ("a stage play", "{p} wrote {x} in 1962.", "{p} reviewed {x} in 1963.", "the person who wrote {x}", "the author of {x}"),
    ("a feature film", "{p} directed {x} in 1978.", "{p} financed {x} in 1977.", "the person who directed {x}", "the filmmaker behind {x}"),
    ("a stone bridge", "{p} designed {x} in 1911.", "{p} inspected {x} in 1932.", "the person who designed {x}", "the architect of {x}"),
    ("a studio album", "{p} recorded {x} in 1983.", "{p} distributed {x} in 1984.", "the person who recorded {x}", "the musician who performed on {x}"),
    ("an oil painting", "{p} painted {x} in 1889.", "{p} bought {x} in 1902.", "the person who painted {x}", "the artist responsible for {x}"),
    ("a football club", "{p} coached {x} in 1996.", "{p} sponsored {x} in 1998.", "the person who coached {x}", "the manager of the players at {x}"),
    ("a comet", "{p} discovered {x} in 1871.", "{p} photographed {x} in 1908.", "the person who discovered {x}", "the first observer of {x}"),
    ("a mountain", "{p} climbed {x} in 1924.", "{p} mapped {x} in 1919.", "the person who climbed {x}", "the mountaineer who reached the summit of {x}"),
    ("a racing yacht", "{p} sailed {x} in 1958.", "{p} insured {x} in 1957.", "the person who sailed {x}", "the skipper of {x}"),
    ("a daily newspaper", "{p} edited {x} in 1935.", "{p} printed {x} in 1931.", "the person who edited {x}", "the journalist in charge of the content of {x}"),
    ("a symphony", "{p} composed {x} in 1854.", "{p} conducted {x} in 1861.", "the person who composed {x}", "the writer of the music of {x}"),
    ("a private school", "{p} led {x} in 1972.", "{p} attended {x} in 1951.", "the person who led {x}", "the head teacher of {x}"),
    ("a steam locomotive", "{p} built {x} in 1866.", "{p} restored {x} in 1959.", "the person who built {x}", "the original maker of {x}"),
    ("a racehorse", "{p} rode {x} in 1949.", "{p} bred {x} in 1944.", "the person who rode {x}", "the jockey of {x}"),
    ("a video game", "{p} programmed {x} in 1991.", "{p} translated {x} in 1993.", "the person who programmed {x}", "the developer of {x}"),
    ("a public library", "{p} opened {x} in 1905.", "{p} robbed {x} in 1922.", "the person who opened {x}", "the official who inaugurated {x}"),
    ("a chess tournament", "{p} won {x} in 1967.", "{p} organized {x} in 1967.", "the person who won {x}", "the champion of {x}"),
    ("a botanical garden", "{p} owned {x} in 1898.", "{p} visited {x} in 1901.", "the person who owned {x}", "the proprietor of {x}"),
    ("a television series", "{p} produced {x} in 2004.", "{p} criticized {x} in 2005.", "the person who produced {x}", "the executive who made {x}"),
    ("a lighthouse", "{p} guarded {x} in 1880.", "{p} painted {x} in 1893.", "the person who guarded {x}", "the keeper of {x}"),
    ("a legal case", "{p} judged {x} in 1976.", "{p} reported {x} in 1976.", "the person who judged {x}", "the magistrate who decided {x}"),
    ("a restaurant", "{p} cooked at {x} in 2009.", "{p} dined at {x} in 2011.", "the person who cooked at {x}", "the chef of {x}"),
    ("a space capsule", "{p} piloted {x} in 1969.", "{p} tested {x} in 1965.", "the person who piloted {x}", "the astronaut who flew {x}"),
]
FIRST = "Alden Bruna Casper Delia Edwin Farah Gideon Helga Ivor Jolanta Kester Leonie Magnus Nadia Osric Petra Quentin Rosalind Stellan Tamsin Ulric Verena Wendell Yolanda".split()
LAST = "Abernall Brockwell Carrowmere Dunstable Eversholt Farnsby Garrick Hollister Ingleby Jessop Kirkbride Langthorne Marchbanks Netherby Ormsby Pendry Quillfeather Ravenhurst Silverton Thackeray Underhill Vosper Wetherall Yardley".split()
THING = "Amberlyn Bellhaven Corvane Drumlin Elmsworth Fenwick Glenmoor Harrowgate Islemere Kestrel Larkspur Merrowdown Northwold Oakhurst Pemberley Ridgeway Stonecroft Thornbury Windermere Yewdale".split()
CITY = "Aberdeen Antwerp Bergen Bologna Bristol Cardiff Cologne Dresden Geneva Ghent Gothenburg Krakow Leipzig Lyon Malaga Nantes Porto Rotterdam Salzburg Seville Tampere Toulouse Turin Utrecht".split()


def build():
    items = []
    for f, (noun, asked, other, cue, paraphrase) in enumerate(FAMILIES):
        for d in range(DRAWS):
            rng = random.Random(f"exp19:{f}:{d}")
            a, b = (f"{x} {y}" for x, y in zip(rng.sample(FIRST, 2), rng.sample(LAST, 2)))
            x, (ca, cb) = THING[d], rng.sample(CITY, 2)
            head = f"{x}. {x} is {noun}."
            bios = [f"{p}. {p} was born in {c} and later moved abroad." for p, c in ((a, ca), (b, cb))]
            versions = []
            for holder in (0, 1):
                p, q = (a, b) if holder == 0 else (b, a)
                s, t = asked.format(p=p, x=x), other.format(p=q, x=x)
                versions += [[holder, 0, f"{head} {s} {t}"], [holder, 1, f"{head} {t} {s}"]]
            # Only one person is named: matching the name is enough. Checks that the format is readable at all.
            single = [[h, 2, f"{head} {asked.format(p=p, x=x)}"] for h, p in enumerate((a, b))]
            for cue_id, who in enumerate((cue, paraphrase)):
                items.append(dict(family=f, draw=d, cue=cue_id, question=f"In which city was {who.format(x=x)} born?",
                                  bios=bios, versions=versions, single=single))
    return items


def check(items):
    assert len(items) == len(FAMILIES) * DRAWS * 2
    for i in items:
        words = [sorted(v[2].replace(".", " ").split()) for v in i["versions"]]
        assert all(w == words[0] for w in words)
        assert len({v[2] for v in i["versions"]}) == 4 and [v[0] for v in i["versions"]] == [0, 0, 1, 1]
        assert not any(n in i["question"] for n in (b.split(".")[0] for b in i["bios"]))
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()


if __name__ == "__main__":
    z = build()
    print(len(z), check(z))
    print(json.dumps(z[0], indent=1))
