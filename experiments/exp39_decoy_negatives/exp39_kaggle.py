"""Experiment 39: does training on the decoys remove their effect? The rules are in PROTOCOL.md.

Three arms differ in which non-supports fill some negative places of exp12's pairs: the random draws ("random"), every decoy
of the step put in ("decoy"), and as many other passages chosen by words shared with the query ("hard"). Each is fitted as
Sel-Evidence iterative and as Sel-Question one shot, seeds 0 to 4, and scored on exp37's questions. Amendment 1 adds a fourth
arm with every non-support as a negative ("all"): reported, with no part in any mark.

One Kaggle script. It fetches the repository at a pinned commit for the code of exp12, exp25, exp26, exp37 and exp38 and for
the saved questions and picks. Outputs, in /kaggle/working/exp39: manifest.json (the pairs of every arm, written before any
fit), replay.json (a saved checkpoint scored again), design.json (the questions), raw.jsonl (one line per arm, selector and
seed), run.json, results.json, and the fitted models under models/.

    python exp39_kaggle.py                  # the registered run
    python exp39_kaggle.py --smoke          # 40 fitting questions, one seed, no decision (or set SMOKE = True below)
    python exp39_kaggle.py --analyze DIR    # CPU, numpy only: recompute results.json from the saved files
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np

SMOKE = False  # Kaggle passes no arguments: set True and push to another kernel id for the smoke run

FULL_PIN = "43ed99aa86790ea73f334819ea2e7b7d3905c616"  # origin/main with exp38's results
DEV = "cuda"
OUT = "/kaggle/working/exp39"
SEEDS = (0, 1, 2, 3, 4)
ARMS = ("random", "decoy", "hard")  # the marked arms
EXTRA = "all"  # amendment 1: every non-support is a negative; described only
SELECTORS = {"iterative": ("evidence", "iter"), "oneshot": ("question_only", "ctrl")}  # name -> (exp19's name, exp12's mode)
CONDITIONS = ("original", "rename_all", "rename_decoys", "rename_supports")
N_NEG, N_FIT, SMOKE_FIT, TOP = 6, 1000, 40, 5
NO_NEW_FIT_AFTER = 10.5 * 3600  # seconds: end in time for Kaggle to keep the output; a re-run reuses it

GAIN, GUARD, TOLERANCE = 0.03, -0.02, 0.005
DRAWS, FLIPS, BOOT_SEED = 10_000, 100_000, 39
EXPECTED = dict(questions=1000, pairs=18101, changed=626, short_steps=2)  # PROTOCOL.md, on the real training file
COHORTS = dict(decoy=744, guard=1318)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(*args):
    subprocess.run(args, check=True)


# ---------------------------------------------------------------- the pairs of the three arms (needs exp12 and exp37)

def step_decoys(y, r):
    """Per step: the non-supports that contain a bridge known at that step (an earlier answer used there or later)."""
    from data import chain, paragraphs_of

    d, ps, ch = r["question_decomposition"], paragraphs_of(r)[1], chain(r)
    links, out = y.links(r), []
    for t in range(len(ch)):
        names = {y.clean(d[j]["answer"]) for j, u in links if j < t <= u and y.clean(d[j]["answer"])}
        out.append([i for i, p in enumerate(ps) if i not in ch and any(y.has(p, n) for n in names)])
    return out


def replacements(y, rows):
    """For each (question, step): the drawn negatives, and what the decoy and the hard arm put at the same places."""
    from data import chain, paragraphs_of, query

    out = []
    for qi, r in enumerate(rows):
        ps, ch = paragraphs_of(r)[1], chain(r)
        non = [i for i in range(len(ps)) if i not in ch]
        decoys = step_decoys(y, r)
        for t in range(len(ch)):
            rng = np.random.default_rng([qi, t])  # exp12 train.py
            drawn = [int(i) for i in rng.choice(non, N_NEG, replace=False)]
            dec = decoys[t]
            kept = [i for i in drawn if i in dec]
            further = [i for i in dec if i not in drawn]
            words = y.long_words(query(r["question"], [ps[i] for i in ch[:t]]))
            hard = sorted((i for i in non if i not in drawn and i not in dec), key=lambda i: (-len(words & y.long_words(ps[i])), i))
            places = [k for k in range(N_NEG - 1, -1, -1) if drawn[k] not in dec]  # drawn non-decoys, last place first
            want = max(0, min(len(further), N_NEG - len(kept)))
            m = min(want, len(hard), len(places))
            new = {a: list(drawn) for a in ARMS} | {EXTRA: non}
            for place, a, b in zip(places[:m], further, hard):
                new["decoy"][place], new["hard"][place] = a, b
            out.append(dict(question=qi, step=t, decoys=dec, drawn_decoys=len(kept), m=m, short=m < want, places=places[:m], negatives=new))
    return out


def arm_pairs(rows, mode, arm, plan):
    """exp12's examples() with the negatives of one arm: same queries, positives, count and order."""
    from data import chain, paragraphs_of, query

    out, at = [], iter(plan)
    for qi, r in enumerate(rows):
        _, ps = paragraphs_of(r)
        ch = chain(r)
        for t in range(len(ch)):
            z = next(at)
            assert (z["question"], z["step"]) == (qi, t)
            q = r["question"] if mode == "ctrl" else query(r["question"], [ps[i] for i in ch[:t]])
            out += [(q, ps[i], 1.0) for i in ch[t:]]
            out += [(q, ps[i], 0.0) for i in z["negatives"][arm]]
    return out


def manifest(y, original, rows):
    """The plan, checked against exp12's examples(), with a hash of every pair list. Written before any fit."""
    plan = replacements(y, rows)
    lists, hashes = {}, {}
    for mode in ("iter", "ctrl"):
        for arm in (*ARMS, EXTRA):
            lists[arm, mode] = arm_pairs(rows, mode, arm, plan)
            hashes[f"{arm}_{mode}"] = hashlib.sha256(json.dumps(lists[arm, mode]).encode()).hexdigest()
        base = lists["random", mode]
        assert base == original(rows, mode), "the random arm is not exp12's pair list"
        for arm in ARMS[1:]:
            own = lists[arm, mode]
            assert len(own) == len(base) and all(a[0] == b[0] and a[2] == b[2] for a, b in zip(own, base))
            assert sum(a != b for a, b in zip(own, base)) <= sum(z["m"] for z in plan)
        gold = lambda z: [v for v in z if v[2]]
        assert gold(lists[EXTRA, mode]) == gold(base)
    totals = dict(questions=len(rows), pairs=len(lists["random", "iter"]), pairs_all=len(lists[EXTRA, "iter"]), changed=sum(z["m"] for z in plan),
                  short_steps=sum(z["short"] for z in plan), drawn_decoys=sum(z["drawn_decoys"] for z in plan),
                  steps=len(plan), steps_with_decoy=sum(bool(z["decoys"]) for z in plan))
    return dict(totals=totals, sha256=hashes, steps=plan)


# ---------------------------------------------------------------- the questions to score

def cohorts(y, record, rows_by_id, fitted_groups, trained_texts, added_texts):
    """From exp37's record: the decoy questions and the guard questions (no decoy under either definition)."""
    from data import chain, paragraphs_of

    out = dict(decoy=[], guard=[])
    for r in record:
        if "dropped" in r:
            continue
        row = rows_by_id[r["id"]]
        titles, ps = paragraphs_of(row)
        assert r["chain"] == chain(row)
        keep = {k: r[k] for k in ("id", "hops", "chain", "group", "whole_file_group")}
        keep["linked_to_training"] = r["whole_file_group"] in fitted_groups
        keep["support_in_training"] = any(ps[i] in trained_texts for i in r["chain"])
        keep["unnamed"] = sum(not y.has(row["question"], titles[i]) for i in r["chain"])  # amendment 2: titles the question does not say
        if r["decoys"]:
            left = any(y.part_left(ps[i], r["bridge"]) for i in [*r["decoys"], *r["chain"]])
            keep.update(bridge=r["bridge"], control=r["control"], decoys=r["decoys"], step=r["step_to"], part_of_bridge_left=left,
                        decoy_added_in_training=any(ps[i] in added_texts for i in r["decoys"]))
            out["decoy"].append(keep)
        elif not any(step_decoys(y, row)):
            out["guard"].append(keep)
    return out


# ---------------------------------------------------------------- analysis (numpy only, from the saved files)

def interval(d, g):
    """d: one value per (seed, question). Mean, and a 95% interval that resamples linked groups and, separately, seeds.
    The same arguments give the same draws, so every arm and cell of a cohort is resampled alike."""
    d = np.atleast_2d(np.asarray(d, float))
    u, g = np.unique(g, return_inverse=True)
    seeds = d.shape[0]
    sums = np.stack([np.bincount(g, row, len(u)) for row in d], 1)  # group x seed
    size = np.bincount(g, minlength=len(u)).astype(float)
    groups, chosen, out = np.random.default_rng(BOOT_SEED), np.random.default_rng([BOOT_SEED, 1]), []
    for at in range(0, DRAWS, 1000):
        n = min(1000, DRAWS - at)
        counts = np.stack([np.bincount(p, minlength=len(u)) for p in groups.integers(0, len(u), (n, len(u)))]).astype(float)
        weight = np.stack([np.bincount(p, minlength=seeds) for p in chosen.integers(0, seeds, (n, seeds))]).astype(float)
        out.append(((counts @ sums) * weight).sum(1) / (seeds * (counts @ size)))
    return dict(mean=float(d.mean()), ci=[float(v) for v in np.percentile(np.concatenate(out), [2.5, 97.5])], n=d.shape[1], groups=len(u))


def sign_flip(d, g):
    """Two-sided p of sum(d) = 0 when the sign of d is flipped for whole linked groups at once."""
    _, g = np.unique(g, return_inverse=True)
    s = np.bincount(g, d)
    seen, rng, count = abs(s.sum()), np.random.default_rng(BOOT_SEED), 0
    for _ in range(FLIPS // 5000):
        count += int((np.abs((rng.integers(0, 2, (5000, len(s))) * 2.0 - 1) @ s) >= seen - 1e-9).sum())
    return (1 + count) / (1 + FLIPS // 5000 * 5000)


def holm(p):
    out, top = {}, 0.0
    for i, k in enumerate(sorted(p, key=p.get)):
        top = max(top, min(1.0, (len(p) - i) * p[k]))
        out[k] = top
    return out


def decide(gain, over_random, guard):
    """PROTOCOL.md: decoy minus hard, decoy minus random on the decoy questions, decoy minus random on the guard."""
    gains = gain["mean"] >= GAIN and gain["ci"][0] > 0 and over_random["ci"][0] > 0
    if gains and guard["ci"][0] > GUARD:
        return "supported"
    if gain["ci"][1] < GAIN:
        return "rejected"
    if gains and guard["ci"][1] < 0:
        return "trade"
    return "inconclusive"


def analyze(raw, design, smoke=False):
    new, guard = design["decoy"], design["guard"]
    seeds = sorted({z["seed"] for z in raw}) if smoke else list(SEEDS)
    got = {(z["arm"], z["selector"], z["seed"]): z for z in raw}
    missing = [f"{a}_{m}_{s}" for a in ARMS for m in SELECTORS for s in seeds or SEEDS if (a, m, s) not in got]
    if missing:
        return dict(smoke=smoke, decision="incomplete", missing=missing)
    extra = all((EXTRA, m, s) in got for m in SELECTORS for s in seeds)
    shown = (*ARMS, EXTRA) if extra else ARMS

    def table(arm, sel, cohort, cond, value, field="picks"):
        """value(picks, question) for every seed and question."""
        questions = new if cohort == "decoy" else guard
        return np.array([[value(got[arm, sel, s][cohort][field][cond][i], q) for i, q in enumerate(questions)] for s in seeds], float)

    exact = lambda p, q: set(p[: len(q["chain"])]) == set(q["chain"])
    picked = lambda p, q: bool(set(p[: len(q["chain"])]) & set(q["decoys"]))
    top = lambda p, q: set(q["chain"]) <= set(p[:TOP])
    other_error = lambda p, q: not exact(p, q) and not picked(p, q)

    def first_decoy(p, q):
        return next((k + 1 for k, j in enumerate(p[: len(q["chain"])]) if j in q["decoys"]), 0)

    e = {(a, m, c): table(a, m, "decoy", c, exact) for a in shown for m in SELECTORS for c in CONDITIONS}
    g = {(a, m): table(a, m, "guard", "original", exact) for a in shown for m in SELECTORS}
    first = {(a, c): table(a, "iterative", "decoy", c, exact, "first_step") for a in shown for c in CONDITIONS}
    chosen = {(a, m, c): table(a, m, "decoy", c, picked) for a in shown for m in SELECTORS for c in CONDITIONS}
    group = {k: np.array([q[k] for q in new]) for k in ("group", "whole_file_group")}
    guard_group = {k: np.array([q[k] for q in guard]) for k in ("group", "whole_file_group")}
    pair = lambda m, a, b: e[a, m, "original"] - e[b, m, "original"]

    def primary(key):
        z = dict(decoy_minus_hard=interval(pair("iterative", "decoy", "hard"), group[key]),
                 decoy_minus_random=interval(pair("iterative", "decoy", "random"), group[key]),
                 guard_decoy_minus_random=interval(g["decoy", "iterative"] - g["random", "iterative"], guard_group[key]))
        z["decision"] = decide(z["decoy_minus_hard"], z["decoy_minus_random"], z["guard_decoy_minus_random"])
        return z

    out = dict(smoke=smoke, decoy_questions=len(new), guard_questions=len(guard), seeds=seeds,
               primary=dict(linked_groups=primary("group"), whole_file_groups=primary("whole_file_group")))
    same = {z["decision"] for z in out["primary"].values()}
    out["decision"] = same.pop() if len(same) == 1 else "inconclusive"

    mean = lambda x: x.mean(0)
    renamed = lambda a: e[a, "iterative", "rename_decoys"] - e[a, "iterative", "original"]
    secondary = dict(renaming_decoys_gives_back=renamed("decoy") - renamed("random"),
                     decoy_picked=chosen["decoy", "iterative", "original"] - chosen["hard", "iterative", "original"],
                     one_shot=pair("oneshot", "decoy", "hard"),
                     iterative_minus_first_step=(e["decoy", "iterative", "original"] - first["decoy", "original"])
                     - (e["random", "iterative", "original"] - first["random", "original"]))
    p = {k: sign_flip(mean(v), group["group"]) for k, v in secondary.items()}
    adjusted = holm(p)
    out["secondary"] = {k: interval(v, group["group"]) | dict(p=p[k], holm=adjusted[k]) for k, v in secondary.items()}

    # described, no mark
    z = out["described"] = {}
    cell = lambda t: {c: float(t[c].mean()) for c in CONDITIONS}
    z["exact_set"] = {a: {m: cell({c: e[a, m, c] for c in CONDITIONS}) for m in SELECTORS} | dict(first_step=cell({c: first[a, c] for c in CONDITIONS})) for a in shown}
    z["decoy_picked"] = {a: {m: cell({c: chosen[a, m, c] for c in CONDITIONS}) for m in SELECTORS} for a in shown}
    z["names_2x2"] = {a: interval((e[a, "iterative", "rename_decoys"] + e[a, "iterative", "rename_supports"]) / 2
                                  - (e[a, "iterative", "original"] + e[a, "iterative", "rename_all"]) / 2, group["group"]) for a in shown}
    z["guard_exact_set"] = {a: {m: float(g[a, m].mean()) for m in SELECTORS} for a in shown}
    z["errors_without_a_decoy"] = {a: {m: float(table(a, m, "decoy", "original", other_error).mean()) for m in SELECTORS} for a in shown}
    z["recall_at_5"] = {a: {m: dict(decoy=float(table(a, m, "decoy", "original", top).mean()),
                                    guard=float(table(a, m, "guard", "original", top).mean())) for m in SELECTORS} for a in shown}
    entry = {a: table(a, "iterative", "decoy", "original", first_decoy) for a in shown}
    z["pick_at_which_a_decoy_first_enters"] = {a: {str(k): float((v == k).mean()) for k in range(0, 5)} for a, v in entry.items()}
    z["next_support_beats_decoy"] = {}
    for a in shown:
        z["next_support_beats_decoy"][a] = {}
        for m in SELECTORS:
            shares = []
            for s in seeds:
                for v in got[a, m, s]["decoy"]["gold"]:
                    z0, rest = v["support"], v["decoys"]
                    shares.append(np.mean([1.0 if z0 > w else 0.5 if z0 == w else 0.0 for w in rest]))
            z["next_support_beats_decoy"][a][m] = float(np.mean(shares))
    z["all_arm"] = "incomplete"
    if extra:  # amendment 1: no mark reads these
        z["all_arm"] = {m: dict(all_minus_random=interval(pair(m, EXTRA, "random"), group["group"]),
                                decoy_minus_all=interval(pair(m, "decoy", EXTRA), group["group"]),
                                guard_all_minus_random=interval(g[EXTRA, m] - g["random", m], guard_group["group"])) for m in SELECTORS}
    z["per_seed_decoy_minus_hard"] = [float(v) for v in pair("iterative", "decoy", "hard").mean(1)]
    whole = group["whole_file_group"]
    largest = Counter(whole.tolist()).most_common(1)[0][0]
    flag = lambda k: np.array([bool(q[k]) for q in new])
    masks = {f"{h}hop": np.array([q["hops"] == h for q in new]) for h in (2, 3, 4)} | dict(
        not_linked_to_training=~flag("linked_to_training"), no_support_in_training=~flag("support_in_training"),
        no_decoy_added_in_training=~flag("decoy_added_in_training"), without_largest_group=whole != largest)
    z["subsets_of_the_primary"] = {k: interval(pair("iterative", "decoy", "hard")[:, m], group["group"][m]) for k, m in masks.items() if m.any()}
    # amendment 2, described only: by how many gold titles do not occur in the question
    z["by_unnamed_titles"] = {}
    for name, questions, groups, table_of in (("decoy", new, group["group"], e), ("guard", guard, guard_group["group"], g)):
        count = np.array([q["unnamed"] for q in questions])
        for k in sorted(set(count.tolist())):
            m = count == k
            cell = z["by_unnamed_titles"].setdefault(str(k), {})
            at = (lambda a: table_of[a, "iterative", "original"]) if name == "decoy" else (lambda a: table_of[a, "iterative"])
            cell[name] = dict(n=int(m.sum()), hops={str(h): int(sum(q["hops"] == h for q, keep in zip(questions, m) if keep)) for h in (2, 3, 4)},
                              exact_set={a: float(at(a)[:, m].mean()) for a in shown},
                              decoy_minus_hard=interval((at("decoy") - at("hard"))[:, m], groups[m]),
                              decoy_minus_random=interval((at("decoy") - at("random"))[:, m], groups[m]))
    if smoke:
        out["decision"] = "smoke: no decision"
        out.pop("primary")
    return out


def analyze_folder(folder):
    folder = Path(folder)
    meta = json.loads((folder / "run.json").read_bytes())
    for name in ("raw.jsonl", "design.json", "manifest.json", "replay.json"):
        assert sha(folder / name) == meta["sha256"][name], f"{name} is not the one of this run"
    raw = [json.loads(line) for line in (folder / "raw.jsonl").read_text().splitlines()]
    replay = json.loads((folder / "replay.json").read_bytes())
    design = json.loads((folder / "design.json").read_bytes())
    if not meta["smoke"] and not replay["valid"]:
        results = dict(smoke=False, decision="void: exp19's checkpoint does not give exp38's picks", replay=replay)
    else:
        results = analyze(raw, design, meta["smoke"]) | dict(replay=replay)
        if not meta["smoke"] and "described" in results:  # reported, not gated: exp38 had 38.8 with exp19's checkpoints
            refit = [[set(p[: len(q["chain"])]) == set(q["chain"]) for p, q in zip(z["decoy"]["picks"]["original"], design["decoy"], strict=True)]
                     for z in raw if z["arm"] == "random" and z["selector"] == "iterative" and z["seed"] < 3]
            results["described"]["random_arm_seeds_0_to_2"] = float(np.mean(refit))
    (folder / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    return results


# ---------------------------------------------------------------- run

def use(exp):
    sys.path[:0] = [str(Path(exp) / n) for n in ("exp12_matched_control", "exp25_oracle_bridge", "exp26_answer_control", "exp37_name_swap", "exp38_decoy_names")]


def provision():
    """The pinned repository (exp38's provision, at this script's pin): (experiments, a1, models, train file, model hashes)."""
    work = Path("/tmp/exp39_" + FULL_PIN[:7])
    work.mkdir(exist_ok=True)
    if not (work / ".git").exists():
        run("git", "-C", str(work), "init", "-q")
    run("git", "-C", str(work), "fetch", "-q", "--depth=1", "https://github.com/arnml/qualiusp2026.git", FULL_PIN)
    run("git", "-C", str(work), "checkout", "-q", "FETCH_HEAD")
    exp = work / "experiments"
    use(exp)
    import exp25_kaggle as x

    found = list(Path("/kaggle/input").rglob("a1/model.safetensors"))
    assert len(found) == 1, found
    a1 = found[0].parent
    assert sha(a1 / "model.safetensors") == x.A1_SHA
    file = Path("/tmp") / x.TRAIN_NAME
    if not file.exists() or sha(file) != x.TRAIN_SHA:
        run("curl", "-fsSL", "--retry", "3", "-o", str(file), x.TRAIN_URL)
    assert sha(file) == x.TRAIN_SHA
    return exp, a1, a1.parent / "models", file, json.loads((exp / "exp19_evidence_controls/results/run.json").read_bytes())["hashes"]


def fit(exp12, rows_pool, arm, mode, seed, n, plan, tag):
    """exp12's main() with this arm's pairs: the recipe of exp19, unchanged."""
    keep = exp12.load, exp12.examples, sys.argv
    exp12.load = lambda split: rows_pool
    exp12.examples = lambda rows, m, n_neg=N_NEG: arm_pairs(rows, m, arm, plan)
    sys.argv = ["train.py", "--mode", mode, "--tag", tag, "--seed", str(seed), "--n-questions", str(n)]
    try:
        exp12.main()
    finally:
        exp12.load, exp12.examples, sys.argv = keep


def score(scorer, y, questions, rows_by_id, selector, conditions):
    """Picks under every condition; on the original text, the first TOP picks, for recall@5 (the first k are the k picks)."""
    import exp25_kaggle as x
    import exp38_kaggle as e38
    from data import paragraphs_of

    before = lambda r, t, p: [r["p"][j] for j in p]
    out = dict(picks={})
    if selector == "iterative":
        out["first_step"] = {}
    for c in conditions:
        data = []
        for q in questions:
            row = rows_by_id[q["id"]]
            question, ps = row["question"], paragraphs_of(row)[1]
            if c != "original":
                question, ps = e38.edit(y, question, ps, q, q["chain"], c)
            data.append(dict(q=question, p=ps, chain=q["chain"]))
        longer = [d | dict(chain=list(range(TOP))) for d in data] if c == "original" else data
        picks = x.greedy(scorer, longer, before) if selector == "iterative" else x.one_pass(scorer, longer)
        out["picks"][c] = [[int(j) for j in v] for v in picks]
        if selector == "iterative":
            out["first_step"][c] = [[int(j) for j in v] for v in x.one_pass(scorer, data)]
    return out


def gold(scorer, y, questions, rows_by_id, selector):
    """With the annotated earlier passages in the query: the score of the next support and of every decoy."""
    import exp38_kaggle as e38

    rows = [rows_by_id[q["id"]] for q in questions]
    scores = e38.gold_against_the_rest(scorer, rows, questions, selector == "iterative")
    out = []
    for q, z in zip(questions, scores, strict=True):
        non = [j for j in range(len(rows_by_id[q["id"]]["paragraphs"])) if j not in q["chain"]]
        assert len(z) == 1 + len(non)
        out.append(dict(support=z[0], decoys=[v for j, v in zip(non, z[1:]) if j in q["decoys"]]))
    return out


def checkpoint(folder, z, origin):
    """One finished arm, selector and seed, written whole or not at all."""
    part = Path(folder) / f"done_{z['arm']}_{z['selector']}_{z['seed']}.tmp"
    part.write_text(json.dumps(dict(origin=origin, line=z)))
    part.replace(part.with_suffix(".json"))


def finished(folders, origin):
    out = {}
    for folder in folders:
        for file in sorted(Path(folder).glob("done_*.json")):
            z = json.loads(file.read_bytes())
            if z["origin"] == origin:
                line = z["line"]
                out[line["arm"], line["selector"], line["seed"]] = line
    return out


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze", metavar="DIR")
    ap.add_argument("--smoke", action="store_true", default=SMOKE)
    return ap.parse_known_args(argv)[0]


def main(argv=None):
    a = parse(argv)
    if a.analyze:
        results = analyze_folder(a.analyze)
        print(json.dumps(results, indent=1))
        return results
    if DEV == "cuda":
        run(sys.executable, "-m", "pip", "install", "-q", "transformers==5.24.1")  # as in exp19
    import torch
    import transformers
    from transformers import AutoTokenizer

    assert DEV != "cuda" or torch.cuda.is_available(), "turn the GPU on"
    started = time.time()
    exp, a1, models, file, hashes = provision()
    use(exp)
    import exp25_kaggle as x
    import exp37_kaggle as y
    import exp38_kaggle as e38
    import train as exp12
    from data import chain, paragraphs_of

    y.DEV = DEV
    exp12.DEV, exp12.A1 = DEV, a1
    out = Path(OUT + ("_smoke" if a.smoke else ""))
    out.mkdir(parents=True, exist_ok=True)
    exp12.MODELS = out / "models"
    with open(file, encoding="utf8") as fh:
        everything = [json.loads(line) for line in fh]
    by = {r["id"]: r for r in everything}
    assert e38.draw(0, 0, 18) == e38.STREAM[0, 0, 18], "numpy does not draw the negatives of exp19's training"

    pool = [by[i] for i in json.loads((exp / "exp12_matched_control/split_ids.json").read_bytes())["train"]]
    n_fit = SMOKE_FIT if a.smoke else N_FIT
    rows = [pool[i] for i in sorted(np.random.default_rng(9).permutation(len(pool))[:n_fit])]  # as exp12 main()
    plan = manifest(y, exp12.examples, rows)
    real = sha(file) == x.TRAIN_SHA and not a.smoke
    if real:
        assert {k: plan["totals"][k] for k in EXPECTED} == EXPECTED, plan["totals"]
    (out / "manifest.json").write_text(json.dumps(plan) + "\n")
    print("pairs", plan["totals"], flush=True)

    if a.smoke:  # fitting questions only: no evaluation question is touched
        names = y.name_pool(rows)
        record = []
        for r, group in zip(rows, x.linked_groups(rows)):
            d = y.design(r, names) if y.links(r) else dict(dropped="no_reference")
            record.append(d | dict(id=r["id"], hops=len(r["question_decomposition"]), chain=chain(r), group=group, whole_file_group=group))
        fitted_groups = set()
    else:
        record, _ = e38.saved_exp37(exp / "exp37_name_swap/results")
        whole = {r["id"]: g for r, g in zip(everything, x.linked_groups(everything))}
        fitted_groups = {whole[r["id"]] for r in rows}
        assert all(r["whole_file_group"] == whole[r["id"]] for r in record)
    trained = set().union(*e38.texts_in_pairs(rows, [[z["negatives"]["random"] for z in plan["steps"] if z["question"] == i] for i in range(len(rows))]))
    added = {paragraphs_of(rows[z["question"]])[1][z["negatives"]["decoy"][k]] for z in plan["steps"] for k in z["places"]}
    design = cohorts(y, record, by, fitted_groups, trained, added)
    if real:
        assert {k: len(v) for k, v in design.items()} == COHORTS, {k: len(v) for k, v in design.items()}
    design_text = json.dumps(design) + "\n"
    (out / "design.json").write_text(design_text)
    print("questions", {k: len(v) for k, v in design.items()}, flush=True)

    tok = AutoTokenizer.from_pretrained(str(a1))
    scorer = y.Scorer(a1, models, dict(hashes), tok)
    replay = dict(valid=False, share_with_another_set=None)
    if not a.smoke:  # the scorer first: a saved checkpoint must give its saved picks
        old = json.loads((exp / "exp38_decoy_names/results/design.json").read_bytes())["new"]
        lines = map(json.loads, (exp / "exp38_decoy_names/results/raw.jsonl").read_text().splitlines())
        saved = next(z for z in lines if z["model"] == "iterative" and z["seed"] == 0)["picks"]["original"]
        saved = {r["id"]: p for r, p in zip(old, saved, strict=True)}
        scorer.load("evidence_s0")
        here = score(scorer, y, design["decoy"], by, "iterative", ("original",))["picks"]["original"]
        differ = float(np.mean([set(p[: len(q["chain"])]) != set(saved[q["id"]]) for p, q in zip(here, design["decoy"])]))
        replay = dict(valid=differ <= TOLERANCE, share_with_another_set=differ, questions=len(here))
    (out / "replay.json").write_text(json.dumps(replay, indent=1) + "\n")
    print("replay", replay, flush=True)

    seeds = SEEDS[:1] if a.smoke else SEEDS
    script = Path(__file__) if "__file__" in globals() else None
    origin = dict(pin=FULL_PIN, smoke=a.smoke, script=sha(script) if script and script.exists() else None,
                  design=hashlib.sha256(design_text.encode()).hexdigest(), pairs=plan["sha256"])
    done = finished([out, *sorted({p.parent for p in Path("/kaggle/input").rglob("done_*.json")})], origin)
    raw, failures, fits = [], {}, {}
    names = ("raw.jsonl", "design.json", "manifest.json", "replay.json")

    def save():
        meta = dict(pin=FULL_PIN, smoke=a.smoke, seeds=list(seeds), start=started, end=time.time(), passes=dict(scorer.passes), failures=failures,
                    fits=fits, versions=[sys.version.split()[0], torch.__version__, transformers.__version__, np.__version__],
                    gpu=torch.cuda.get_device_name(0) if DEV == "cuda" else "none", sha256={n: sha(out / n) for n in names},
                    reused=sorted("_".join(map(str, k)) for k in done), script_sha256=origin["script"])
        (out / "run.json").write_text(json.dumps(meta, indent=1) + "\n")

    with (out / "raw.jsonl").open("w") as fh:
        for z in done.values():
            raw.append(z)
            fh.write(json.dumps(z) + "\n")
            checkpoint(out, z, origin)
        fh.flush()
        save()
        # the marked arms first, every seed; the all-negatives arm after them
        jobs = [(s, arm, m) for s in seeds for arm in ARMS for m in SELECTORS] + [(s, EXTRA, m) for s in seeds for m in SELECTORS]
        for s, arm, selector in jobs:
            kind, mode = SELECTORS[selector]
            if (arm, selector, s) in done or not (a.smoke or replay["valid"]):
                continue
            if time.time() - started > NO_NEW_FIT_AFTER:
                failures["out_of_time"] = "some fits were not started; push again with this output attached"
                break
            tag = f"{arm}_{kind}_s{s}"
            try:
                t0 = time.time()
                fit(exp12, pool, arm, mode, s, n_fit, plan["steps"], tag)
                fits[tag] = dict(seconds=round(time.time() - t0, 1), sha256=sha(exp12.MODELS / tag / "model" / "model.safetensors"))
                t0, before = time.time(), Counter(scorer.passes)
                scorer.models, scorer.hashes[tag] = exp12.MODELS, fits[tag]["sha256"]
                scorer.load(tag)
                z = dict(arm=arm, selector=selector, seed=s, model_sha256=fits[tag]["sha256"])
                z["decoy"] = score(scorer, y, design["decoy"], by, selector, CONDITIONS)
                z["decoy"]["gold"] = gold(scorer, y, design["decoy"], by, selector)
                z["guard"] = score(scorer, y, design["guard"], by, selector, ("original",))
                z.update(seconds=round(time.time() - t0, 1), passes=dict(scorer.passes - before))
            except Exception:  # noqa: BLE001 - keep the other fits; a missing one makes the analysis "incomplete"
                failures[tag] = traceback.format_exc()
                print("FAILED", tag, failures[tag], flush=True)
            else:
                raw.append(z)
                checkpoint(out, z, origin)
                fh.write(json.dumps(z) + "\n")
                fh.flush()
                if a.smoke:
                    shutil.rmtree(exp12.MODELS / tag)
            save()
            print(tag, round(time.time() - started), "s", dict(scorer.passes), flush=True)
    results = analyze_folder(out)
    print(json.dumps(results, indent=1))
    print("DECISION", results["decision"], "| failed:", list(failures))
    return results


if __name__ == "__main__":
    main()
