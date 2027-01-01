"""Experiment 38: why does a decoy beat the next evidence passage? Inference only, with the checkpoints of exp19.

A decoy is a passage that is no evidence and already contains the bridge name (exp37's definition and questions).

Part A, names (new questions with a decoy): a 2 x 2 of which name the supporting passages carry and which the decoys carry.
Part B, coverage (training questions): does a decoy that happened to be sampled as a negative lose to the gold passage more
often than one that was never sampled, and how do both compare with decoys of new questions?

One Kaggle script; the rules are in PROTOCOL.md. It fetches the repository at a pinned commit for the code of exp12, exp25,
exp26 and exp37 and for the saved results of exp37. Outputs, in /kaggle/working/exp38: design.json (the new and the
training questions), raw.jsonl (one line per model and seed), parity.json, run.json, results.json.

    python exp38_kaggle.py                  # the registered run
    python exp38_kaggle.py --smoke          # a few questions, one seed, no decision (or set SMOKE = True below)
    python exp38_kaggle.py --analyze DIR    # CPU, numpy only: recompute results.json from the saved files
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np

SMOKE = False  # Kaggle passes no arguments: set True and push to another kernel id for the smoke run

PIN = "244e54caf42b54a7b0d2e86f99caba5f7a7f6a6a"  # origin/main with the exp37 results
DEV = "cuda"
OUT = "/kaggle/working/exp38"
SEEDS = (0, 1, 2)
MODELS = {"iterative": "evidence", "oneshot": "question_only"}
SELECTORS = ("iterative", "first_step", "oneshot")
CONDITIONS = ("original", "rename_all", "rename_decoys", "rename_supports")
SAVED = ("original", "rename_all")  # also run by exp37: the validity check
N_NEG = 6  # exp12 train.py

NAME_MARK, TOLERANCE = 0.05, 0.005
DRAWS, FLIPS, BOOT_SEED = 10_000, 100_000, 38

# the first draws of exp12's negatives under numpy 2.4.6, the version of exp19's session: (question, step, passages) -> draws
STREAM = {(0, 0, 18): [4, 8, 7, 5, 0, 11], (1, 1, 18): [4, 10, 5, 17, 6, 9], (7, 2, 17): [12, 2, 3, 15, 16, 6],
          (999, 3, 16): [6, 9, 11, 0, 8, 1]}
# ids of the 1,000 fitted questions and every step's draw, made under numpy 2.4.6 from the SHA-checked training file
NEGATIVES_SHA = "7f20011ff58497ff0bae0fbbd4daf99abaab10649c01c97c1b15e7fd092b245c"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(*args):
    subprocess.run(args, check=True)


def draw(qi, t, n):
    """Positions, among the n non-supporting passages, that exp12 train.py samples for question qi at step t."""
    return np.random.default_rng([qi, t]).choice(n, N_NEG, replace=False).tolist()


# ---------------------------------------------------------------- design (needs exp12 and exp37 on sys.path)

def edit(y, question, ps, e, chain, condition):
    """original and rename_all are exp37's; the other two rename the same bridge in one half only."""
    if condition in SAVED:
        return y.edit(question, ps, e, condition)
    assert condition in ("rename_decoys", "rename_supports")
    ps = list(ps)
    for i in e["decoys"] if condition == "rename_decoys" else chain:
        ps[i] = y.swap(ps[i], e["bridge"], e["control"])
    if condition == "rename_supports":
        question = y.swap(question, e["bridge"], e["control"])
    return question, ps


def new_record(y, row, r):
    """One exp37 question with a decoy, with what the slices need."""
    from data import chain, paragraphs_of

    titles, ps = paragraphs_of(row)
    assert r["chain"] == chain(row) and r["decoys"] == [i for i, p in enumerate(ps) if i not in r["chain"] and y.has(p, r["bridge"])]
    left = any(y.part_left(ps[i], r["bridge"]) for i in [*r["decoys"], *r["chain"]])
    keep = ("id", "hops", "chain", "group", "whole_file_group", "bridge", "control", "decoys")
    return {k: r[k] for k in keep} | dict(step=r["step_to"], part_of_bridge_left=left,
                                          decoy_shares_a_support_title=any(titles[d] == titles[c] for d in r["decoys"] for c in r["chain"]))


def fitted_questions(everything, exp):
    """The 1,000 training questions of exp19, in the order train.py saw them: the position is the seed of the negatives."""
    pool = json.loads((Path(exp) / "exp12_matched_control/split_ids.json").read_bytes())["train"]
    by = {r["id"]: r for r in everything}
    return [by[pool[i]] for i in sorted(np.random.default_rng(9).permutation(len(pool))[:1000])]


def negatives_digest(fit):
    from data import chain

    z = [[r["id"], [draw(i, t, len(r["paragraphs"]) - len(chain(r))) for t in range(len(chain(r)))]] for i, r in enumerate(fit)]
    return hashlib.sha256(json.dumps(z, separators=(",", ":")).encode()).hexdigest()


def training_negatives(fit):
    """The negatives of every (question, step), read from train.py's own examples() and checked against draw()."""
    import train
    from data import chain, paragraphs_of, query

    pairs, k, out = train.examples(fit, "iter"), 0, []
    for qi, r in enumerate(fit):
        ps, ch = paragraphs_of(r)[1], chain(r)
        non = [i for i in range(len(ps)) if i not in ch]
        steps = []
        for t in range(len(ch)):
            block = pairs[k : k + len(ch) - t + N_NEG]
            k += len(block)
            at = [non[j] for j in draw(qi, t, len(non))]
            q = query(r["question"], [ps[i] for i in ch[:t]])
            assert block == [(q, ps[i], 1.0) for i in ch[t:]] + [(q, ps[i], 0.0) for i in at], (qi, t)
            steps.append(sorted(at))
        out.append(steps)
    assert k == len(pairs)
    return out


def texts_in_pairs(fit, negatives):
    """For each training question, the passage texts that any of ITS training pairs showed."""
    from data import chain, paragraphs_of

    out = []
    for r, steps in zip(fit, negatives, strict=True):
        ps = paragraphs_of(r)[1]
        out.append({ps[i] for i in set(chain(r)).union(*steps)})
    return out


def seen_elsewhere(r, i, shown, count):
    """Non-supports of question i whose text another question's pairs showed, as gold or negative."""
    from data import chain, paragraphs_of

    ps = paragraphs_of(r)[1]
    return [j for j, p in enumerate(ps) if j not in chain(r) and count[p] > (p in shown[i])]


def training_record(y, r, steps, group):
    """exp37's bridge and decoys for a training question; no control name is needed."""
    from data import chain, paragraphs_of

    d, ps, ch = r["question_decomposition"], paragraphs_of(r)[1], chain(r)
    z = dict(id=r["id"], hops=len(d), chain=ch, group=group, sampled=steps, passages=len(ps))
    found = [(j, t) for j, t in y.links(r) if y.clean(d[j]["answer"]) and y.has(ps[ch[t]], y.clean(d[j]["answer"]))]
    if not found:
        return z | dict(dropped="no_bridge")
    j, t = found[0]
    name = y.clean(d[j]["answer"])
    return z | dict(bridge=name, step=t, decoys=[i for i, p in enumerate(ps) if i not in ch and y.has(p, name)])


def gold_against_the_rest(score, rows, record, iterative):
    """At the step that needs the bridge, with the gold passages before it: score of the next support and of every non-support."""
    from data import paragraphs_of, query

    pairs, sizes = [], []
    for r, e in zip(rows, record, strict=True):
        if "dropped" in e or not e["decoys"]:
            sizes.append(0)
            continue
        ps, t = paragraphs_of(r)[1], e["step"]
        q = query(r["question"], [ps[i] for i in e["chain"][:t]]) if iterative else r["question"]
        own = [(q, ps[e["chain"][t]]), *((q, ps[i]) for i in range(len(ps)) if i not in e["chain"])]
        pairs += own
        sizes.append(len(own))
    z, out, k = score(pairs), [], 0
    for n in sizes:
        out.append([float(v) for v in z[k : k + n]] if n else None)
        k += n
    return out


# ---------------------------------------------------------------- analysis (numpy only, from the saved files)

def ratios(num, den, g, strata, weights, rng):
    """Per draw of whole groups: sum over strata of weight * sum(num) / sum(den), renormalised over the strata present.
    num, den: one value per unit. strata: the stratum of each unit. Returns (point, draws)."""
    u, g = np.unique(g, return_inverse=True)
    parts = [(w, np.bincount(g, num * (strata == s), len(u)), np.bincount(g, den * (strata == s), len(u)))
             for s, w in weights.items()]

    def value(counts):
        total, mass = 0.0, 0.0
        for w, a, b in parts:
            n, d = counts @ a, counts @ b
            with np.errstate(divide="ignore", invalid="ignore"):
                total = total + np.where(d > 0, w * n / np.where(d > 0, d, 1), 0.0)
            mass = mass + np.where(d > 0, w, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            return total / mass

    out = []
    for at in range(0, DRAWS, 1000):
        pick = rng.integers(0, len(u), (min(1000, DRAWS - at), len(u)))
        counts = np.stack([np.bincount(p, minlength=len(u)) for p in pick]).astype(float)
        out.append(value(counts))
    return float(value(np.ones((1, len(u))))[0]), np.concatenate(out)


def ci(draws):
    return [float(v) for v in np.nanpercentile(draws, [2.5, 97.5])]


def mean_ci(d, g):
    """Mean of one value per question and its 95% interval over linked groups."""
    rng = np.random.default_rng(BOOT_SEED)
    point, draws = ratios(d, np.ones(len(d)), g, np.zeros(len(d)), {0: 1.0}, rng)
    return dict(n=len(d), groups=len(np.unique(g)), mean=point, ci=ci(draws))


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


def interaction(cell):
    """Mismatched names minus matched names, per question."""
    return (cell["rename_decoys"] + cell["rename_supports"]) / 2 - (cell["original"] + cell["rename_all"]) / 2


def mark(mean, interval, at):
    if mean >= at and interval[0] > 0:
        return "supported"
    return "rejected" if interval[1] < at else "inconclusive"


def names_part(got, new, seeds):
    """Part A: exact set and decoy picks under the four name combinations."""
    n = range(len(new))
    exact = {(m, c): np.mean([[set(got[m, s][c][i]) == set(new[i]["chain"]) for i in n] for s in seeds], 0)
             for m in SELECTORS for c in CONDITIONS}
    decoy = {(m, c): np.mean([[bool(set(got[m, s][c][i]) & set(new[i]["decoys"])) for i in n] for s in seeds], 0)
             for m in SELECTORS for c in CONDITIONS}
    col = lambda k: np.array([r[k] for r in new])
    group, whole, hops = col("group"), col("whole_file_group"), col("hops")

    def part(mask, g=group):
        z = dict(n=int(mask.sum()), exact_set={m: {c: float(exact[m, c][mask].mean()) for c in CONDITIONS} for m in SELECTORS},
                 decoy_picked={m: {c: float(decoy[m, c][mask].mean()) for c in CONDITIONS} for m in SELECTORS})
        for m in SELECTORS:
            z[f"names_{m}"] = mean_ci(interaction({c: exact[m, c][mask] for c in CONDITIONS}), g[mask])
            # positive: a decoy is picked more often when it carries the name of the supports
            z[f"draw_{m}"] = mean_ci(-interaction({c: decoy[m, c][mask] for c in CONDITIONS}), g[mask])
        # what renaming the decoys alone gives back: the harm that the decoys do as written
        z["decoys_renamed_minus_original"] = mean_ci(exact["iterative", "rename_decoys"][mask] - exact["iterative", "original"][mask], g[mask])
        z["names_from_picks"] = mean_ci(interaction({c: exact["iterative", c][mask] - exact["first_step", c][mask]
                                                     for c in CONDITIONS}), g[mask])
        return z

    everyone = np.ones(len(new), bool)
    out = dict(all=part(everyone), groups_over_whole_file=part(everyone, whole))
    slices = {f"{h}hop": hops == h for h in (2, 3, 4)} | dict(
        renaming_leaves_no_word_of_the_bridge=~col("part_of_bridge_left").astype(bool),
        no_decoy_shares_a_support_title=~col("decoy_shares_a_support_title").astype(bool))
    out["slices"] = {k: part(m) for k, m in slices.items() if m.any()}
    per_seed = [interaction({c: np.array([set(got["iterative", s][c][i]) == set(new[i]["chain"]) for i in n], float)
                             for c in CONDITIONS}).mean() for s in seeds]
    out["per_seed"] = [float(v) for v in per_seed]
    d = {k: interaction({c: exact[k, c] for c in CONDITIONS}) for k in SELECTORS}
    p = dict(names_from_picks=sign_flip(d["iterative"] - d["first_step"], group), names_first_step=sign_flip(d["first_step"], group),
             names_oneshot=sign_flip(d["oneshot"], group),
             draw_iterative=sign_flip(interaction({c: decoy["iterative", c] for c in CONDITIONS}), group))
    out["tests"] = dict(p=p, holm=holm(p), primary_p=sign_flip(d["iterative"], group))
    picks = out["all"]["names_from_picks"]

    def primary(z):
        first = mark(z["names_iterative"]["mean"], z["names_iterative"]["ci"], NAME_MARK)
        return "inconclusive" if first == "supported" and not z["decoys_renamed_minus_original"]["ci"][0] > 0 else first

    marks = {primary(out["all"]), primary(out["groups_over_whole_file"])}
    out["mark"] = marks.pop() if len(marks) == 1 else "inconclusive"
    out["from_the_earlier_picks"] = bool(picks["ci"][0] > 0 and out["groups_over_whole_file"]["names_from_picks"]["ci"][0] > 0)
    return out


def wins(scores, record, seeds, key):
    """Per question and per kind of passage: weighted share of non-supports that the next support beats (a tie counts half).
    Returns {category: (num, den)} with den = 1 for a question that has a passage of that category, and hops and group."""
    rows = [(i, r) for i, r in enumerate(record) if "dropped" not in r and r["decoys"]]
    names = ("decoy_here", "decoy_never", "decoy_other", "decoy_never_fresh", "rest_here", "rest_never", "decoy_any", "rest_any")
    num = {k: np.zeros(len(rows)) for k in names}
    den = {k: np.zeros(len(rows)) for k in names}
    for at, (i, r) in enumerate(rows):
        non = [j for j in range(r["passages"]) if j not in r["chain"]]
        won = np.zeros(len(non))
        for s in seeds:
            z = np.array(scores[s][i])
            assert len(z) == 1 + len(non)
            won += (z[0] > z[1:]) + 0.5 * (z[0] == z[1:])
        won /= len(seeds)
        ever = set().union(*r["sampled"]) if key == "train" else set()
        for j, w in zip(non, won):
            kind = "decoy" if j in r["decoys"] else "rest"
            cats = [f"{kind}_any"]
            if key == "train":
                here = j in r["sampled"][r["step"]]
                cats += [f"{kind}_here"] if here else [f"{kind}_never"] if j not in ever else ["decoy_other"] if kind == "decoy" else []
                if kind == "decoy" and j not in ever and j not in r["seen_elsewhere"]:
                    cats.append("decoy_never_fresh")  # its text was in no training pair at all
            for c in cats:
                num[c][at] += w
                den[c][at] += 1
    for c in names:  # each question counts once in a category, however many passages it has there
        num[c] = np.divide(num[c], den[c], out=np.zeros(len(rows)), where=den[c] > 0)
        den[c] = (den[c] > 0).astype(float)
    hops = np.array([r["hops"] for _, r in rows])
    return {c: (num[c], den[c]) for c in names}, hops, np.array([r["group"] for _, r in rows])


def coverage_part(train_scores, new_scores, train, new, seeds):
    """Part B, per model: gold against decoy at the decisive step, standardised to the hop mix of the new decoy questions."""
    mix = Counter(r["hops"] for r in new)
    weights = {h: n / len(new) for h, n in sorted(mix.items())}
    out = dict(weights={str(h): w for h, w in weights.items()})
    for m in MODELS:
        rng = lambda: np.random.default_rng(BOOT_SEED)  # the same draws of groups for every category of one sample
        if not any("dropped" not in r and r["decoys"] for r in train):
            continue
        t, th, tg = wins(train_scores[m], train, seeds, "train")
        v, vh, vg = wins(new_scores[m], new, seeds, "new")
        val = {k: ratios(*t[k], tg, th, weights, rng())
               for k in ("decoy_here", "decoy_never", "decoy_other", "decoy_never_fresh", "rest_here", "rest_never")}
        rng_new = np.random.default_rng(BOOT_SEED + 1)  # another sample, independent draws
        val["new_decoy"] = ratios(*v["decoy_any"], vg, vh, weights, rng_new)
        val["new_rest"] = ratios(*v["rest_any"], vg, vh, weights, np.random.default_rng(BOOT_SEED + 1))
        show = lambda point, draws: dict(mean=float(point), ci=ci(draws))
        z = dict(beaten_by_gold={k: show(*x) for k, x in val.items()},
                 questions={k: int(t[k][1].sum()) for k in ("decoy_here", "decoy_never", "decoy_other", "decoy_never_fresh")} | dict(new=len(vg)),
                 # described only, no mark and no interval: the two sides are not comparable sets of questions (PROTOCOL.md)
                 coverage=float(val["decoy_here"][0] - val["decoy_never"][0]),
                 generalisation=float(val["decoy_never"][0] - val["new_decoy"][0]),
                 coverage_beyond_rest=float((val["decoy_here"][0] - val["decoy_never"][0]) - (val["rest_here"][0] - val["rest_never"][0])),
                 questions_with_both=int((t["decoy_here"][1] * t["decoy_never"][1]).sum()),
                 error_on_trained_decoys=show(1 - val["decoy_here"][0], 1 - val["decoy_here"][1]))
        out[m] = z
    return out


def free_running(raw, train, base, seeds):
    """Exact set of the free selectors, training questions against new ones, with and without a decoy, same hop mix."""
    mix = Counter(r["hops"] for r in base)
    weights = {h: n / len(base) for h, n in sorted(mix.items())}
    got = {(z["model"], z["seed"]): z["train_picks"] for z in raw}
    at = [i for i, r in enumerate(train) if "dropped" not in r]
    out = {}
    for m in MODELS:
        t = np.mean([[set(got[m, s][i]) == set(train[i]["chain"]) for i in at] for s in seeds], 0)
        v = np.array([r["exact"][m] for r in base])
        z = {}
        for name, want in (("no_decoy", False), ("decoy", True)):
            own = np.array([bool(train[i]["decoys"]) == want for i in at])
            new = np.array([r["decoy"] == want for r in base])
            for label, x, hops, group, mask in (("train", t, np.array([train[i]["hops"] for i in at]), np.array([train[i]["group"] for i in at]), own),
                                                ("new", v, np.array([r["hops"] for r in base]), np.array([r["group"] for r in base]), new)):
                if not mask.any():
                    continue
                point, draws = ratios(x[mask], np.ones(mask.sum()), group[mask], hops[mask], weights, np.random.default_rng(BOOT_SEED))
                z[f"{label}_{name}"] = dict(n=int(mask.sum()), exact_set=float(point), ci=ci(draws))
        out[m] = z
    return out


def without_marks(z):
    if not isinstance(z, dict):
        return z
    return {k: without_marks(v) for k, v in z.items() if not k.startswith("mark") and k != "from_the_earlier_picks"}


def analyze(raw, design, parity, smoke=False):
    """raw: one dict per (model, seed); design: new, train and base questions; parity: see check_parity."""
    new, train, base = design["new"], design["train"], design["base"]
    seeds = sorted({z["seed"] for z in raw}) if smoke else list(SEEDS)
    have = {(z["model"], z["seed"]) for z in raw}
    missing = [(m, s) for m in MODELS for s in seeds or SEEDS if (m, s) not in have]
    out = dict(smoke=smoke, new_questions=len(new), training_questions=len(train),
               training_with_a_decoy=sum("dropped" not in r and bool(r["decoys"]) for r in train), parity=parity)
    failed = any(v > TOLERANCE for v in parity.get("share_with_another_set", {}).values())
    if not smoke and (failed or not missing and not parity["valid"]):
        return dict(out, decision="void: the saved picks of exp37 are not reproduced")
    if missing:
        return dict(out, decision="incomplete", missing=missing)
    got = {(z["model"], z["seed"]): z["picks"] for z in raw} | {("first_step", z["seed"]): z["first_step"] for z in raw if "first_step" in z}
    out["names"] = names_part(got, new, seeds)
    scores = lambda k: {m: {z["seed"]: z[k] for z in raw if z["model"] == m} for m in MODELS}
    out["coverage"] = coverage_part(scores("train_scores"), scores("new_scores"), train, new, seeds)
    out["free_running"] = free_running(raw, train, base, seeds)
    out["decision"] = "smoke: no decision" if smoke else out["names"]["mark"]
    return without_marks(out) if smoke else out


def check_parity(raw, new, saved):
    """The picks of original and rename_all against those saved by exp37. saved: {(model, seed): {condition: {id: picks}}}."""
    sets = {}
    for z in raw:
        for name, picks in (("picks", z["picks"]), ("first_step", z.get("first_step"))):
            if picks is None:
                continue
            model = z["model"] if name == "picks" else "first_step"
            for c in SAVED:
                if c in picks:
                    old = saved[model, z["seed"]][c]
                    sets[f"{model}_s{z['seed']}_{c}"] = float(np.mean([set(p) != set(old[r["id"]]) for p, r in zip(picks[c], new, strict=True)]))
    return dict(share_with_another_set=sets, valid=len(sets) == len(SEEDS) * len(SELECTORS) * len(SAVED) and all(v <= TOLERANCE for v in sets.values()))


def analyze_folder(folder):
    folder = Path(folder)
    meta = json.loads((folder / "run.json").read_bytes())
    for name in ("raw.jsonl", "design.json", "parity.json"):
        assert sha(folder / name) == meta["sha256"][name], f"{name} is not the one of this run"
    raw = [json.loads(line) for line in (folder / "raw.jsonl").read_text().splitlines()]
    results = analyze(raw, json.loads((folder / "design.json").read_bytes()), json.loads((folder / "parity.json").read_bytes()), meta["smoke"])
    (folder / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    return results


# ---------------------------------------------------------------- run

def provision():
    """The pinned repository, the models and the pinned training file: (experiments, a1, models, train file, model hashes)."""
    work = Path("/tmp/exp38_" + PIN[:7])
    work.mkdir(exist_ok=True)
    if not (work / ".git").exists():
        run("git", "-C", str(work), "init", "-q")
    run("git", "-C", str(work), "fetch", "-q", "--depth=1", "https://github.com/arnml/qualiusp2026.git", PIN)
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


def use(exp):
    sys.path[:0] = [str(Path(exp) / n) for n in ("exp12_matched_control", "exp25_oracle_bridge", "exp26_answer_control", "exp37_name_swap")]


def saved_exp37(folder):
    """exp37's record and picks, checked against the hashes of its run."""
    meta = json.loads((folder / "run.json").read_bytes())
    for name in ("raw.jsonl", "allocation.json"):
        assert sha(folder / name) == meta["sha256"][name], name
    record = json.loads((folder / "allocation.json").read_bytes())
    picks = {}
    for z in map(json.loads, (folder / "raw.jsonl").read_text().splitlines()):
        for model, own in ((z["model"], z["picks"]), ("first_step", z.get("first_step"))):
            if own:
                picks[model, z["seed"]] = {c: {r["id"]: p for r, p in zip(record, own[c], strict=True) if p is not None} for c in SAVED}
    return record, picks


def checkpoint(folder, z, origin):
    """One finished model and seed, written whole or not at all."""
    part = Path(folder) / f"done_{z['model']}_{z['seed']}.tmp"
    part.write_text(json.dumps(dict(origin=origin, line=z)))
    part.replace(part.with_suffix(".json"))


def finished(folders, origin):
    """The checkpoints of an interrupted run of this same script, pin, design and kind: {"model_seed": line}."""
    out = {}
    for folder in folders:
        for file in sorted(Path(folder).glob("done_*.json")):
            z = json.loads(file.read_bytes())
            if z["origin"] == origin:
                out[f"{z['line']['model']}_{z['line']['seed']}"] = z["line"]
    order = lambda k: (out[k]["seed"], list(MODELS).index(out[k]["model"]))  # the order a single run writes them in
    return {k: out[k] for k in sorted(out, key=order)}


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
        run(sys.executable, "-m", "pip", "install", "-q", "transformers==5.24.1")  # as in exp19 and exp37
    import torch
    import transformers
    from transformers import AutoTokenizer

    assert DEV != "cuda" or torch.cuda.is_available(), "turn the GPU on"
    got = {k: draw(*k) for k in STREAM}
    assert got == STREAM, f"numpy {np.__version__} does not draw the negatives of exp19's training: {got}"
    started = time.time()
    exp, a1, models, file, hashes = provision()
    use(exp)
    import exp25_kaggle as x
    import exp37_kaggle as y
    from data import chain, paragraphs_of

    y.DEV = DEV
    out = Path(OUT + ("_smoke" if a.smoke else ""))
    out.mkdir(parents=True, exist_ok=True)
    with open(file, encoding="utf8") as fh:
        everything = [json.loads(line) for line in fh]
    by = {r["id"]: r for r in everything}

    # new questions: those of exp37 with a decoy; base: all of exp37's, with its saved exact sets
    record, saved = saved_exp37(exp / "exp37_name_swap/results")
    used = [r for r in record if "dropped" not in r]
    new = [new_record(y, by[r["id"]], r) | dict(passages=len(by[r["id"]]["paragraphs"])) for r in used if r["decoys"]]
    ran = sorted({s for _, s in saved})
    assert a.smoke or ran == list(SEEDS), ran
    base = [dict(id=r["id"], hops=r["hops"], group=r["group"], decoy=bool(r["decoys"]),
                 exact={m: float(np.mean([set(saved[m, s]["original"][r["id"]]) == set(r["chain"]) for s in ran])) for m in MODELS})
            for r in used]

    # training questions, in the order of train.py
    fit = fitted_questions(everything, exp)
    assert sha(file) != x.TRAIN_SHA or negatives_digest(fit) == NEGATIVES_SHA, "the negatives are not those of exp19"
    negatives = training_negatives(fit)
    shown = texts_in_pairs(fit, negatives)
    count = Counter(p for texts in shown for p in texts)
    train = [training_record(y, r, z, g) | dict(seen_elsewhere=seen_elsewhere(r, i, shown, count))
             for i, (r, z, g) in enumerate(zip(fit, negatives, x.linked_groups(fit), strict=True))]

    seeds = SEEDS
    if a.smoke:
        seeds = SEEDS[:1]
        new, fit, train = new[:: max(1, len(new) // 24)], fit[::25], train[::25]
    rows = [by[r["id"]] for r in new]
    design = dict(new=new, train=train, base=base, numpy=np.__version__)
    design_text = json.dumps(design) + "\n"
    (out / "design.json").write_text(design_text)
    print("new", len(new), dict(Counter(r["hops"] for r in new)), "| training", len(train), "with a decoy",
          sum("dropped" not in r and bool(r["decoys"]) for r in train), "| numpy", np.__version__, flush=True)

    scorer = y.Scorer(a1, models, hashes, AutoTokenizer.from_pretrained(str(a1)))
    script = Path(__file__) if "__file__" in globals() else None
    origin = dict(pin=PIN, smoke=a.smoke, script=sha(script) if script and script.exists() else None,
                  design=hashlib.sha256(design_text.encode()).hexdigest())
    done = finished([out, *sorted({p.parent for p in Path("/kaggle/input").rglob("done_*.json")})], origin)
    raw, failures = [], {}

    def save(extra=()):
        """After every model, so that a crash leaves a folder that --analyze can read."""
        parity = check_parity([*raw, *extra], new, saved)
        (out / "parity.json").write_text(json.dumps(parity, indent=1) + "\n")
        meta = dict(pin=PIN, smoke=a.smoke, seeds=list(seeds), start=started, end=time.time(), passes=dict(scorer.passes), failures=failures,
                    versions=[sys.version.split()[0], torch.__version__, transformers.__version__, np.__version__],
                    gpu=torch.cuda.get_device_name(0) if DEV == "cuda" else "none",
                    sha256={n: sha(out / n) for n in ("raw.jsonl", "design.json", "parity.json")}, reused=sorted(done),
                    script_sha256=sha(script) if script and script.exists() else None)
        (out / "run.json").write_text(json.dumps(meta, indent=1) + "\n")
        return parity

    def data(condition):
        res = []
        for row, e in zip(rows, new, strict=True):
            q, p = edit(y, row["question"], paragraphs_of(row)[1], e, e["chain"], condition)
            res.append(dict(q=q, p=p, chain=e["chain"]))
        return res

    picked_before = lambda r, t, p: [r["p"][j] for j in p]
    train_data = [dict(q=r["question"], p=paragraphs_of(r)[1], chain=chain(r)) for r in fit]
    stopped = []
    with (out / "raw.jsonl").open("w") as fh:
        for z in done.values():
            raw.append(z)
            fh.write(json.dumps(z) + "\n")
            checkpoint(out, z, origin)
        fh.flush()
        save()
        for s in seeds:
            for name, tag in MODELS.items():
                if stopped:
                    break
                if f"{name}_{s}" in done:
                    continue
                t0, before, iterative = time.time(), Counter(scorer.passes), name == "iterative"
                try:
                    scorer.load(f"{tag}_s{s}")
                    z = dict(model=name, seed=s, picks={})
                    if iterative:
                        z["first_step"] = {}
                    for c in CONDITIONS:
                        d = data(c)
                        z["picks"][c] = [[int(j) for j in v] for v in (x.greedy(scorer, d, picked_before) if iterative else x.one_pass(scorer, d))]
                        if iterative:
                            z["first_step"][c] = [[int(j) for j in v] for v in x.one_pass(scorer, d)]
                        if c in SAVED and not a.smoke:
                            here = check_parity([z], new, saved)
                            if any(v > TOLERANCE for v in here["share_with_another_set"].values()):
                                stopped.append(z)
                                raise y.NotReproduced(here)
                    free = x.greedy(scorer, train_data, picked_before) if iterative else x.one_pass(scorer, train_data)
                    z["train_picks"] = [[int(j) for j in v] for v in free]
                    z["train_scores"] = gold_against_the_rest(scorer, fit, train, iterative)
                    z["new_scores"] = gold_against_the_rest(scorer, rows, new, iterative)
                except y.NotReproduced as stop:
                    failures[f"{name}_s{s}"] = f"parity: {stop.args[0]['share_with_another_set']}"
                    print("STOPPED", name, "seed", s, failures[f"{name}_s{s}"], flush=True)
                except Exception:  # noqa: BLE001 - keep the other models; a missing one makes the analysis "incomplete"
                    failures[f"{name}_s{s}"] = traceback.format_exc()
                    print("FAILED", name, "seed", s, failures[f"{name}_s{s}"], flush=True)
                else:
                    z.update(seconds=round(time.time() - t0, 1), passes=dict(scorer.passes - before))
                    raw.append(z)
                    checkpoint(out, z, origin)
                    fh.write(json.dumps(z) + "\n")
                    fh.flush()
                parity = save(stopped)
                print(name, "seed", s, round(time.time() - started), "s", dict(scorer.passes), "parity", parity["valid"], flush=True)
    results = analyze_folder(out)
    print(json.dumps(results, indent=1))
    print("DECISION", results["decision"], "| failed:", list(failures))
    return results


if __name__ == "__main__":
    main()
