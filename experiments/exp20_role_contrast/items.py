"""Constructed role items. Two people hold two roles for one thing. The question asks for one of the roles.

Both verbs of a relation are asked equally often, so no verb is tied to 'the answer'. Train and test share no verb.
"""
import hashlib
import json
import random

# thing | verb 1, participle | verb 2, participle
TRAIN = """a software company|founded,founded|audited,audited
a stage play|wrote,written|reviewed,reviewed
a feature film|directed,directed|financed,financed
a stone bridge|designed,designed|inspected,inspected
a studio album|recorded,recorded|distributed,distributed
an oil painting|painted,painted|bought,bought
a football club|coached,coached|sponsored,sponsored
a comet|discovered,discovered|photographed,photographed
a mountain|climbed,climbed|mapped,mapped
a racing yacht|sailed,sailed|insured,insured
a daily newspaper|edited,edited|printed,printed
a symphony|composed,composed|conducted,conducted
a private school|led,led|attended,attended
a steam locomotive|built,built|restored,restored
a racehorse|rode,ridden|bred,bred
a video game|programmed,programmed|translated,translated
a public library|opened,opened|robbed,robbed
a chess tournament|won,won|organized,organized
a botanical garden|owned,owned|visited,visited
a television series|produced,produced|criticized,criticized
a lighthouse|guarded,guarded|repaired,repaired
a legal case|judged,judged|reported,reported
a space capsule|piloted,piloted|tested,tested
a charity|chaired,chaired|sued,sued
a vineyard|planted,planted|inherited,inherited
a hotel|managed,managed|renovated,renovated
a railway line|proposed,proposed|surveyed,surveyed
a dictionary|compiled,compiled|published,published
a cathedral|consecrated,consecrated|sketched,sketched
a perfume|created,created|marketed,marketed
a hospital|funded,funded|staffed,staffed
a sculpture|carved,carved|stole,stolen
a museum|curated,curated|burgled,burgled
a wrestling show|hosted,hosted|filmed,filmed
a trade union|represented,represented|infiltrated,infiltrated
a vaccine|developed,developed|patented,patented
a nature reserve|protected,protected|purchased,purchased
a radio station|launched,launched|censored,censored
a cargo ship|commanded,commanded|sank,sunk
a poem|recited,recited|memorized,memorized""".splitlines()
TEST = """a shipping firm|established,established|liquidated,liquidated
a ballet|choreographed,choreographed|danced,danced
a novel|authored,authored|illustrated,illustrated
a concert hall|inaugurated,inaugurated|demolished,demolished
a violin|crafted,crafted|played,played
a mural|commissioned,commissioned|vandalized,vandalized
a rowing team|trained,trained|captained,captained
an island|governed,governed|explored,explored
a glacier|measured,measured|crossed,crossed
a sailing boat|steered,steered|rented,rented
a monthly magazine|typeset,typeset|banned,banned
an opera|sang,sung|staged,staged
a monastery|endowed,endowed|looted,looted
a windmill|operated,operated|dismantled,dismantled
a falcon|tamed,tamed|sold,sold
a search engine|coded,coded|hacked,hacked
a swimming pool|cleaned,cleaned|drained,drained
a rose garden|landscaped,landscaped|watered,watered
a documentary|narrated,narrated|subtitled,subtitled
a fortress|besieged,besieged|defended,defended
a treaty|drafted,drafted|signed,signed
a satellite|engineered,engineered|tracked,tracked
a coal mine|leased,leased|abandoned,abandoned
a railway station|decorated,decorated|evacuated,evacuated
a canal|dug,dug|widened,widened
a codebook|deciphered,deciphered|smuggled,smuggled
a chapel|blessed,blessed|occupied,occupied
a cheese|invented,invented|imported,imported
a clinic|administered,administered|investigated,investigated
a bronze statue|cast,cast|melted,melted
a gallery|rebuilt,rebuilt|flooded,flooded
a circus|promoted,promoted|boycotted,boycotted
a political party|unified,unified|betrayed,betrayed
a fertilizer|synthesized,synthesized|exported,exported
a dam|approved,approved|sabotaged,sabotaged
a podcast|moderated,moderated|transcribed,transcribed
a submarine|navigated,navigated|raised,raised
a folk song|popularized,popularized|arranged,arranged
a castle|fortified,fortified|surrendered,surrendered
a tapestry|wove,woven|auctioned,auctioned""".splitlines()
FIRST = "Alden Bruna Casper Delia Edwin Farah Gideon Helga Ivor Jolanta Kester Leonie Magnus Nadia Osric Petra Quentin Rosalind Stellan Tamsin Ulric Verena Wendell Yolanda".split()
LAST = "Abernall Brockwell Carrowmere Dunstable Eversholt Farnsby Garrick Hollister Ingleby Jessop Kirkbride Langthorne Marchbanks Netherby Ormsby Pendry Quillfeather Ravenhurst Silverton Thackeray Underhill Vosper Wetherall Yarrow".split()
THING = "Amberlyn Bellhaven Corvane Drumlin Elmsworth Fenwick Glenmoor Harrowgate Islemere Kestrel Larkspur Merrowdown Northwold Oakhurst Pemberley Ridgeway Stonecroft Thornbury Windermere Yewdale".split()
CITY = "Aberdeen Antwerp Bergen Bologna Bristol Cardiff Cologne Dresden Geneva Ghent Gothenburg Krakow Leipzig Lyon Malaga Nantes Porto Rotterdam Salzburg Seville Tampere Toulouse Turin Utrecht".split()

# (a, va, pa) asked role: person, verb, participle; (o, vo, po) other role. Each pattern gives the two orders.
PATTERNS = {
    "active": lambda x, a, va, pa, o, vo, po: (f"{a} {va} {x}. {o} {vo} {x}.", f"{o} {vo} {x}. {a} {va} {x}."),
    "passive": lambda x, a, va, pa, o, vo, po: (f"{x} was {pa} by {a}. {x} was {po} by {o}.", f"{x} was {po} by {o}. {x} was {pa} by {a}."),
    "coordinated": lambda x, a, va, pa, o, vo, po: (f"{a} {va} {x}, while {o} {vo} it.", f"{o} {vo} {x}, while {a} {va} it."),
    "participle": lambda x, a, va, pa, o, vo, po: (f"{x}, {pa} by {a}, was later {po} by {o}.", f"{x}, {po} by {o}, was later {pa} by {a}."),
    # Two traps with opposite surface rules. The name nearest to the asked verb is always wrong in the first,
    # and the first name in the sentence of the asked verb is always wrong in the second.
    "appositive": lambda x, a, va, pa, o, vo, po: (f"{a}, a friend of {o}, {va} {x}. {o}, a friend of {a}, {vo} {x}.",
                                                   f"{o}, a friend of {a}, {vo} {x}. {a}, a friend of {o}, {va} {x}."),
    "fronted": lambda x, a, va, pa, o, vo, po: (f"After meeting {o}, {a} {va} {x}. After meeting {a}, {o} {vo} {x}.",
                                                f"After meeting {a}, {o} {vo} {x}. After meeting {o}, {a} {va} {x}."),
}
SEEN, UNSEEN, TRAPS = ("active", "passive"), ("coordinated", "participle", "appositive", "fronted"), ("appositive", "fronted")
ASK = {"train": "In which city was the person who {v} {x} born?", "test": "What is the birthplace of the person who {v} {x}?"}


def parse(line):
    thing, *roles = line.split("|")
    return thing, [r.split(",") for r in roles]


def item(split, rel, draw, pattern):
    thing, roles = parse((TRAIN if split == "train" else TEST)[rel])
    # Draws 2k and 2k+1 share people and thing. They ask for the two different verbs of the same passages.
    rng = random.Random(f"exp20:{split}:{rel}:{draw // 2}")
    # Three people: the third never appears in a passage (used by the name-sufficient arm)
    people = [f"{f} {l}" for f, l in zip(rng.sample(FIRST, 3), rng.sample(LAST, 3))]
    x, cities = rng.choice(THING), rng.sample(CITY, 3)
    asked, other = roles[draw % 2], roles[1 - draw % 2]
    versions = []
    for holder in (0, 1):
        a, o = people[holder], people[1 - holder]
        versions += [(holder, k, f"{x}. {x} is {thing}. {s}") for k, s in enumerate(PATTERNS[pattern](x, a, *asked, o, *other))]
    return dict(question=ASK[split].format(v=asked[0], x=x), versions=versions,
                bios=[f"{p}. {p} was born in {c} and later moved abroad." for p, c in zip(people, cities)])


def training_pairs(arm, draws):
    """(earlier passage, question, right biography, wrong biography). The arms differ only in the last field."""
    out = []
    for rel in range(len(TRAIN)):
        for d in range(draws):
            z = item("train", rel, d, SEEN[(d // 2) % 2])
            for holder, _, text in z["versions"]:
                out.append((text, z["question"], z["bios"][holder], z["bios"][1 - holder if arm == "role_contrast" else 2]))
    return out


def test_items(draws=20):
    out = []
    for split, n in (("test", len(TEST)), ("train", len(TRAIN))):
        for pattern in PATTERNS:
            for rel in range(n):
                for d in range(draws):
                    z = item(split, rel, d + (1000 if split == "train" else 0), pattern)  # new people for training relations
                    out.append(dict(z, split=split, pattern=pattern, rel=rel, draw=d, bios=z["bios"][:2]))
    return out


def check():
    verbs = {s: {w for t in ts for r in parse(t)[1] for w in r} for s, ts in (("train", TRAIN), ("test", TEST))}
    assert not verbs["train"] & verbs["test"], verbs["train"] & verbs["test"]
    assert len({parse(t)[0] for t in TRAIN + TEST}) == len(TRAIN + TEST)
    for ts in (TRAIN, TEST):
        v = [r[0] for t in ts for r in parse(t)[1]]
        assert len(ts) == 40 and len(set(v)) == 80 and all(len(r) == 2 and all(r) for t in ts for r in parse(t)[1])
    a, b = (training_pairs(k, 16) for k in ("role_contrast", "name_sufficient"))
    assert [r[:3] for r in a] == [r[:3] for r in b] and all(x[3] != y[3] for x, y in zip(a, b))
    assert all(r[3].split(".")[0] in r[0] for r in a) and not any(r[3].split(".")[0] in r[0] for r in b)
    for z in test_items(2):
        w = [sorted(v[2].lower().replace(".", " ").replace(",", " ").split()) for v in z["versions"]]
        assert w[0] == w[2] and w[1] == w[3]  # exchanging the roles never changes the words
        assert w[0] == w[1]
    t = test_items(2)
    for z, y in zip(t[::2], t[1::2]):  # the same four passages with the other verb asked, so the right person changes
        assert z["question"] != y["question"] and z["bios"] == y["bios"]
        assert {(1 - h, s) for h, _, s in z["versions"]} == {(h, s) for h, _, s in y["versions"]}
    return hashlib.sha256(json.dumps([a, b, test_items()]).encode()).hexdigest()


if __name__ == "__main__":
    print(check(), len(training_pairs("role_contrast", 16)), len(test_items()))
    for p in PATTERNS:
        z = item("test", 0, 0, p)
        print(z["question"], *[v[2] for v in z["versions"][:2]], sep="\n  ")
