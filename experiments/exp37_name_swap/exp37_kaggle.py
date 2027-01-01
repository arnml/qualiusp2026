"""Experiment 37: does the iterative selector follow bridge names? Text interventions on MuSiQue. No training.

One bridge name per question (the answer of an earlier subquestion that a later one refers to) is added to a passage that
is no evidence, renamed everywhere, or renamed only in the next evidence passage. A control name, the bridge of another
question, goes through the same edits. The trained selectors of exp19 (Sel-Question one shot, Sel-Evidence iterative,
seeds 0 to 2) choose again under each condition.

One Kaggle script; the rules are in PROTOCOL.md. It fetches the repository at a pinned commit for the exp12, exp25 and
exp26 code, the split ids and the model hashes. Outputs, in /kaggle/working/exp37: allocation.json (questions, names,
edited passages), raw.jsonl (picks in order; one line per model and seed, written as soon as it is done), parity.json,
run.json, results.json.

    python exp37_kaggle.py                  # the registered run
    python exp37_kaggle.py --smoke          # a few questions, one seed, no decision (or set SMOKE = True below)
    python exp37_kaggle.py --analyze DIR    # CPU, numpy only: recompute results.json from the saved files
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
import traceback
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

SMOKE = False  # Kaggle passes no arguments: set True and push to another kernel id for the smoke run

PIN = "746cac66a6ccbb5db2f1d3fb577b2ca5f9e0916e"  # as exp36
DEV = "cuda"
OUT = "/kaggle/working/exp37"
SEEDS = (0, 1, 2)
MODELS = {"iterative": "evidence", "oneshot": "question_only"}  # name here -> name of the exp19 checkpoint
CONDITIONS = ("original", "inject_bridge", "inject_control", "rename_all", "break_chain")
SIZES = (2, 3, 4)
MAX_LENGTH, LONG = 512, 508  # exp26's pair-by-pair truncation
HOST_WORDS = 250  # the sentence goes at the end of a passage, so a very long one could lose it

TWO_HOP, MAX_GROUP = 1156, 10  # exp36's selection

MARGIN, RENAME_LIMIT, RETAINED, ALPHA, TOLERANCE = 0.05, 0.02, 0.5, 0.05, 0.005
DRAWS, FLIPS, BOOT_SEED = 10_000, 100_000, 37


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def order(kind, *parts):
    """A fixed pseudo-random order that depends on nothing but the ids."""
    return hashlib.sha256(":".join(["exp37", kind, *map(str, parts)]).encode()).hexdigest()


def run(*args):
    subprocess.run(args, check=True)


# ---------------------------------------------------------------- questions (exp36's choose, unchanged)

def choose(everything, x, exp):
    """The fitted questions, the evaluation questions and the evaluation record of each (group, hops, chain ...).

    Evaluation: every 3 and 4 hop question of exp25, plus two-hop questions under the same exclusions, added by whole
    linked groups: only groups without a 3 or 4 hop question and with at most MAX_GROUP members, in a fixed hash order.
    """
    from data import chain, paragraphs_of

    load = lambda name: json.loads((Path(exp) / name).read_bytes())
    pool = load("exp12_matched_control/split_ids.json")["train"]
    by = {r["id"]: r for r in everything}
    fit = [by[pool[i]] for i in sorted(np.random.default_rng(9).permutation(len(pool))[:1000])]  # as in exp12 train.py
    atoms = {z["id"] for r in fit for z in r["question_decomposition"]}
    read = {i for v in load("exp13_cascade/split_ids.json").values() for i in v}
    read |= {i for i, _ in load("exp19_evidence_controls/allocation.json")["test"]}
    ok = []
    for r in everything:
        d = r["question_decomposition"]
        if len(d) in SIZES and r["id"] not in read and not {z["id"] for z in d} & atoms \
                and len({z["paragraph_support_idx"] for z in d}) == len(d) and len(r["paragraphs"]) == 20:
            ok.append(r)
    ok.sort(key=lambda r: r["id"])
    members = {}
    for r, g in zip(ok, x.linked_groups(ok)):
        members.setdefault(g, []).append(r)
    hops = lambda r: len(r["question_decomposition"])
    chosen = {r["id"]: g for g, rs in members.items() for r in rs if hops(r) > 2}
    old = {i for i, _ in load("exp25_oracle_bridge/results/allocation.json")}
    assert set(chosen) == old, "the 3 and 4 hop questions are not those of exp25"
    two = 0
    for g in sorted(members, key=lambda g: hashlib.sha256(("exp36:" + members[g][0]["id"]).encode()).hexdigest()):
        rs = members[g]
        if len(rs) <= MAX_GROUP and all(hops(r) == 2 for r in rs) and two + len(rs) <= TWO_HOP:
            two += len(rs)
            chosen.update({r["id"]: g for r in rs})
    whole = {r["id"]: g for r, g in zip(everything, x.linked_groups(everything))}
    known = {p for r in fit for p in paragraphs_of(r)[1]}
    rows = [by[i] for i in sorted(chosen)]
    record = []
    for r in rows:
        ps, ch = paragraphs_of(r)[1], chain(r)
        record.append(dict(id=r["id"], hops=hops(r), chain=ch, group=chosen[r["id"]], whole_file_group=whole[r["id"]],
                           support_seen_in_fitting=any(ps[j] in known for j in ch)))
    return fit, rows, record


# ---------------------------------------------------------------- names in text

QUOTES = "['\u2019\u2018`]"


@lru_cache(None)
def pattern(name):
    """Matches name as whole words, in any case, with any spacing and any kind of apostrophe.

    A digit at an edge is not part of a longer number: "5" is not in "5,000" or "1.5".
    """
    body = r"\s+".join(re.sub(QUOTES, lambda _: QUOTES, re.escape(w)) for w in name.split())
    left = (r"(?<!\w)" if re.match(r"\w", name[0]) else "") + (r"(?<!\d[.,])" if name[0].isdigit() else "")
    right = (r"(?!\w)" if re.match(r"\w", name[-1]) else "") + (r"(?![.,]\d)" if name[-1].isdigit() else "")
    return re.compile(left + body + right, re.I)


def has(text, name):
    return pattern(name).search(text) is not None


def swap(text, name, new):
    return pattern(name).sub(lambda _: new, text)


def add_sentence(text, name):
    return f"{text} This also concerns {name}" + ("" if name.endswith(".") else ".")


def clean(answer):
    """An annotated answer without outer spaces and commas ("Texas,")."""
    return answer.strip(" \t\n,;:")


def kind(name):
    """Names are exchanged only within a kind: number of words, has a digit, starts with a capital, all capitals."""
    first = next((c for c in name if c.isalpha()), "")
    return len(name.split()), any(c.isdigit() for c in name), first.isupper(), name.isupper()


def relation(question):
    """What the subquestion asks: 'X >> director' -> 'director', otherwise its first word."""
    return question.split(">>")[-1].strip().lower() if ">>" in question else (question.lower().split() or [""])[0]


def long_words(text):
    return set(re.findall(r"\w{4,}", text.lower()))


def part_left(passage, name):
    """Whether a word of name is still in passage once the whole name is taken out (articles and the like do not count)."""
    words = lambda t: set(re.findall(r"\w+", t.lower()))
    own = words(name) - {"a", "an", "and", "de", "in", "la", "of", "on", "the"} or words(name)
    return bool(own & words(swap(passage, name, " ")))


def links(r):
    """(earlier step, later step) for every #n of the decomposition, last first."""
    d = r["question_decomposition"]
    out = [(int(n) - 1, t) for t, z in enumerate(d) for n in set(re.findall(r"#(\d+)", z["question"]))]
    return sorted((z for z in out if 0 <= z[0] < z[1]), key=lambda z: (-z[1], -z[0]))


def name_pool(rows):
    """Bridge answers of rows by kind, and by kind and relation."""
    names = sorted({(clean(z["answer"]), relation(z["question"])) for r in rows for z in
                    (r["question_decomposition"][j] for j, _ in links(r)) if clean(z["answer"])})
    pool = {}
    for name, rel in names:
        pool.setdefault(kind(name), {})[name.lower()] = name
        pool.setdefault((kind(name), rel), {})[name.lower()] = name
    return {k: sorted(v.values()) for k, v in pool.items()}


def find_control(r, text, name, rel, pool):
    """Another question's bridge of the same kind that is nowhere in text, the question and its passages together.

    In order of preference: no long word of it is in text and it answers the same relation; no long word; same relation;
    any. Within each, the first in hash order.
    """
    own, seen = {clean(z["answer"]).lower() for z in r["question_decomposition"]}, long_words(text)
    buckets = [(same, sorted(pool.get(k, ()), key=lambda c: order("name", r["id"], c)))
               for same, k in ((True, (kind(name), rel)), (False, kind(name)))]
    for strict in (True, False):
        for same, names in buckets:
            for c in names:
                shares = bool(long_words(c) & seen)
                if not (strict and shares) and c.lower() not in own and not has(text, c) and not has(c, name):
                    return dict(control=c, same_relation=same, control_word_seen=shares)
    return None


def design(r, pool):
    """The edits of one question, or the reason why it has none."""
    from data import chain, paragraphs_of

    d, ps, ch = r["question_decomposition"], paragraphs_of(r)[1], chain(r)
    every = links(r)
    if not every:
        return dict(dropped="no_reference")
    found = [(j, t) for j, t in every if clean(d[j]["answer"]) and has(ps[ch[t]], clean(d[j]["answer"]))]
    if not found:
        return dict(dropped="bridge_not_in_later_passage")
    j, t = found[0]
    name = clean(d[j]["answer"])
    decoys = [i for i, p in enumerate(ps) if i not in ch and has(p, name)]
    hosts = [i for i, p in enumerate(ps) if i not in ch and i not in decoys and len(p.split()) <= HOST_WORDS]
    if not hosts:
        return dict(dropped="no_host_passage")
    control = find_control(r, "\n".join([r["question"], *ps]), name, relation(d[j]["question"]), pool)
    if control is None:
        return dict(dropped="no_control_name")
    return dict(bridge=name, **control, step_from=j, step_to=t, later=ch[t], decoys=decoys,
                host=min(hosts, key=lambda i: order("host", r["id"], i)), bridge_in_earlier_passage=has(ps[ch[j]], name),
                bridge_in_question=has(r["question"], name), passages_with_bridge=sum(has(p, name) for p in ps),
                part_of_bridge_left=part_left(ps[ch[t]], name))


def edit(question, ps, e, condition):
    """Question and passages under a condition. e: design() of the question."""
    ps = list(ps)
    if condition == "inject_bridge":
        ps[e["host"]] = add_sentence(ps[e["host"]], e["bridge"])
    elif condition == "inject_control":
        ps[e["host"]] = add_sentence(ps[e["host"]], e["control"])
    elif condition == "rename_all":
        question, *ps = (swap(p, e["bridge"], e["control"]) for p in [question, *ps])
    elif condition == "break_chain":
        ps[e["later"]] = swap(ps[e["later"]], e["bridge"], e["control"])
    else:
        assert condition == "original"
    return question, ps


# ---------------------------------------------------------------- analysis (numpy only, from the saved files)

def boot(columns, g, f):
    """95% interval of f(sums of the columns), resampling linked groups."""
    u, g = np.unique(g, return_inverse=True)
    rng, sums, out = np.random.default_rng(BOOT_SEED), np.stack([np.bincount(g, c, len(u)) for c in columns]), []
    for at in range(0, DRAWS, 1000):
        pick = rng.integers(0, len(u), (min(1000, DRAWS - at), len(u)))
        with np.errstate(divide="ignore", invalid="ignore"):
            out.append(f(*(s[pick].sum(1) for s in sums)))
    return [float(v) for v in np.nanpercentile(np.concatenate(out), [2.5, 97.5])]


def interval(d, g):
    """Mean of d, one value per question, and its 95% interval."""
    return dict(n=len(d), groups=len(np.unique(g)), mean=float(d.mean()), ci=boot([d, np.ones(len(d))], g, lambda a, b: a / b))


def sign_flip(d, g):
    """Two-sided p of sum(d) = 0 when the sign of d is flipped for whole linked groups at once."""
    _, g = np.unique(g, return_inverse=True)
    s = np.bincount(g, d)
    seen, rng, count = abs(s.sum()), np.random.default_rng(BOOT_SEED), 0
    for _ in range(FLIPS // 5000):
        count += int((np.abs((rng.integers(0, 2, (5000, len(s))) * 2.0 - 1) @ s) >= seen - 1e-9).sum())
    return (1 + count) / (1 + FLIPS // 5000 * 5000)


def holm(p):
    """Holm-adjusted p values of a dict."""
    out, top = {}, 0.0
    for i, k in enumerate(sorted(p, key=p.get)):
        top = max(top, min(1.0, (len(p) - i) * p[k]))
        out[k] = top
    return out


def analyze(raw, record, parity, smoke=False):
    """raw: one dict per (model, seed); record: one dict per evaluation question; parity: see check_parity."""
    got = {(z["model"], z["seed"]): z["picks"] for z in raw} | {("first_step", z["seed"]): z["first_step"] for z in raw if "first_step" in z}
    seeds = sorted({z["seed"] for z in raw}) if smoke else SEEDS
    missing = [(m, s) for m in MODELS for s in seeds or SEEDS if (m, s) not in got]
    dropped = Counter(r["dropped"] for r in record if "dropped" in r)
    out = dict(smoke=smoke, questions=len(record), dropped=dict(dropped), parity=parity)
    # a void run reports no contrast and no mark: a model that fails parity, or a complete run that is not valid
    failed = any(v is not None and v > TOLERANCE for v in parity.get("share_with_another_set", {}).values())
    if not smoke and (failed or not missing and not parity["valid"]):
        return dict(out, decision="void: the original condition does not reproduce exp26")
    if missing:
        return dict(out, decision="incomplete", missing=missing)
    at = [i for i, r in enumerate(record) if "dropped" not in r]
    used = [record[i] for i in at]
    col = lambda f, kind=None: np.array([f(r) for r in used], kind)
    hops, group, whole = col(lambda r: r["hops"]), col(lambda r: r["group"]), col(lambda r: r["whole_file_group"])
    decoy = col(lambda r: len(r["decoys"]) > 0)
    picks = lambda m, c, s: [got[m, s][c][i] for i in at]
    exact = {(m, c): np.array([[set(p) == set(r["chain"]) for p, r in zip(picks(m, c, s), used, strict=True)] for s in seeds], float)
             for m in (*MODELS, "first_step") for c in CONDITIONS}
    host = {(m, c): np.array([[r["host"] in p for p, r in zip(picks(m, c, s), used, strict=True)] for s in seeds], float)
            for m in MODELS for c in CONDITIONS[:3]}
    out.update(used=len(used), groups=len(np.unique(group)), decoy_questions=int(decoy.sum()))

    def part(mask, g=group):
        """Every contrast on a subset of the questions."""
        cell = lambda d: interval(d.mean(0)[mask], g[mask])
        z = dict(exact_set={m: {c: float(exact[m, c][:, mask].mean()) for c in CONDITIONS} for m in (*MODELS, "first_step")})
        z["injection_first_step"] = cell(exact["first_step", "inject_control"] - exact["first_step", "inject_bridge"])
        for m in MODELS:
            # drop under the bridge minus drop under the control: the original condition cancels
            z[f"injection_{m}"] = cell(exact[m, "inject_control"] - exact[m, "inject_bridge"])
            z[f"drop_{m}"] = {c: cell(exact[m, "original"] - exact[m, c]) for c in CONDITIONS[1:]}
            z[f"host_picked_{m}"] = dict({c: float(v[:, mask].mean()) for (k, c), v in host.items() if k == m},
                                         difference=cell(host[m, "inject_bridge"] - host[m, "inject_control"]))
        z["injection_iterative_minus_oneshot"] = cell(exact["iterative", "inject_control"] - exact["iterative", "inject_bridge"]
                                                      - exact["oneshot", "inject_control"] + exact["oneshot", "inject_bridge"])
        z["gain"] = {c: cell(exact["iterative", c] - exact["oneshot", c]) for c in CONDITIONS}
        z["gain_same_model"] = {c: cell(exact["iterative", c] - exact["first_step", c]) for c in CONDITIONS}
        return z

    everyone = np.ones(len(used), bool)
    out["all"] = everything = part(everyone)
    flag = lambda k: col(lambda r: r[k], bool)
    slices = {f"{h}hop": hops == h for h in SIZES} | dict(
        decoy=decoy, no_decoy=~decoy, control_answers_same_relation=flag("same_relation"), control_shares_no_word=~flag("control_word_seen"),
        bridge_in_earlier_passage=flag("bridge_in_earlier_passage"), no_part_of_bridge_left=~flag("part_of_bridge_left"),
        no_support_seen_in_fitting=~flag("support_seen_in_fitting"))
    out["slices"] = {k: part(m) for k, m in slices.items() if m.any()}
    out["groups_over_whole_file"] = part(everyone, whole)
    primary = (exact["iterative", "inject_control"] - exact["iterative", "inject_bridge"]).mean(1)
    out["per_seed"] = dict(injection_iterative=[float(v) for v in primary])

    gain = {c: (exact["iterative", c] - exact["oneshot", c]).mean(0) for c in CONDITIONS}
    same = {c: (exact["iterative", c] - exact["first_step", c]).mean(0) for c in CONDITIONS}  # one checkpoint, with and without its picks
    noise = {m: everything[f"drop_{m}"]["rename_all"]["mean"] for m in MODELS}
    valid = all(abs(v) <= RENAME_LIMIT for v in noise.values())
    contrast = (exact["iterative", "inject_control"] - exact["iterative", "inject_bridge"]).mean(0)
    harm = (exact["iterative", "original"] - exact["iterative", "inject_bridge"]).mean(0)
    above_half = same["break_chain"] - RETAINED * same["original"]

    def marks(g):
        """The two marks under one grouping of the questions."""
        c, h = interval(contrast, g), interval(harm, g)
        first = "supported" if c["mean"] >= MARGIN and c["ci"][0] > 0 and h["ci"][0] > 0 else \
            "rejected" if c["ci"][1] < MARGIN else "inconclusive"
        if not valid or interval(same["original"], g)["ci"][0] <= 0:
            return dict(primary=first, break_chain="undefined")
        low, high = interval(above_half, g)["ci"]
        return dict(primary=first, break_chain="less_than_half" if high < 0 else "half_or_more" if low > 0 else "inconclusive")

    has_gain = interval(same["original"], group)["ci"][0] > 0
    kept = lambda after, base: dict(share=float(after.sum() / base.sum()), ci=boot([after, base], group, lambda a, b: a / b)) \
        if base.sum() > 0 else None
    out["break_chain"] = dict(rename_all_drop=noise, valid=valid, original_gain_above_zero=has_gain,
                              minus_half_of_original=interval(above_half, group),
                              retained=kept(same["break_chain"], same["original"]) if has_gain else None,
                              retained_against_rename_all=kept(same["break_chain"], same["rename_all"]) if has_gain else None,
                              retained_over_oneshot=kept(gain["break_chain"], gain["original"]))
    # how often the bridge survives truncation in the query of the step after the earlier support was picked
    shown = {c: [v for z in raw if "seen" in z for i in at if (v := z["seen"][c][i]) is not None] for c in CONDITIONS}
    out["bridge_in_query"] = {c: dict(steps=len(v), share=float(np.mean(v))) for c, v in shown.items() if v}

    # decoys: difference between the gains of two sets of questions. apart sums to it, and has mean zero in every group if they are equal
    out["decoy"] = None
    g0 = gain["original"]
    if decoy.any() and (~decoy).any():
        a, b = decoy.astype(float), (~decoy).astype(float)
        apart = (b / b.sum() - a / a.sum()) * (g0 - g0.mean())
        out["decoy"] = dict(gain_without=interval(g0[~decoy], group[~decoy]), gain_with=interval(g0[decoy], group[decoy]),
                            without_minus_with=dict(mean=float(apart.sum()), ci=boot([g0 * b, b, g0 * a, a], group, lambda p, q, r, s: p / q - r / s)))
    injected = {m: (exact[m, "inject_control"] - exact[m, "inject_bridge"]).mean(0) for m in MODELS}
    chosen = {m: (host[m, "inject_bridge"] - host[m, "inject_control"]).mean(0) for m in MODELS}
    p = dict(injection_oneshot=sign_flip(injected["oneshot"], group),
             injection_iterative_minus_oneshot=sign_flip(injected["iterative"] - injected["oneshot"], group),
             host_picked_iterative=sign_flip(chosen["iterative"], group), host_picked_oneshot=sign_flip(chosen["oneshot"], group),
             break_chain_keeps_other_than_half=sign_flip(above_half, group),
             decoy_gain_difference=sign_flip(apart, group) if out["decoy"] else 1.0)
    out["tests"] = dict(p=p, holm=holm(p), primary_against_zero=sign_flip(injected["iterative"], group))

    if smoke:
        return dict(out, marks=None, decision="smoke: no decision")
    # a mark holds only if linked groups over the evaluated questions and over the whole file agree on it
    under = dict(linked_groups=marks(group), whole_file_groups=marks(whole))
    both = {k: v if v == under["whole_file_groups"][k] else "inconclusive" for k, v in under["linked_groups"].items()}
    out["marks"] = dict(both, by_grouping=under)
    out["decision"] = both["primary"]
    return out


def check_parity(raw, record, exp):
    """The picks of the original condition against those saved by exp26, on its 3 and 4 hop questions.

    The mark is on the chosen set; the share that differs in order is given too.
    """
    folder = Path(exp)
    ids = [i for i, _ in json.loads((folder / "exp25_oracle_bridge/results/allocation.json").read_bytes())]
    old = {z["seed"]: z["picks"] for z in map(json.loads, (folder / "exp26_answer_control/results/raw.jsonl").read_text().splitlines())}
    place = {r["id"]: i for i, r in enumerate(record)}
    sets, orders = {}, {}
    for z in raw:
        saved = dict(zip(ids, old[z["seed"]][{"iterative": "e_iter", "oneshot": "q_only"}[z["model"]]], strict=True))
        pairs = [(z["picks"]["original"][place[i]], v) for i, v in saved.items() if i in place]
        key = f"{z['model']}_s{z['seed']}"
        sets[key] = float(np.mean([set(a) != set(b) for a, b in pairs])) if pairs else None
        orders[key] = float(np.mean([a != b for a, b in pairs])) if pairs else None
    return dict(share_with_another_set=sets, share_with_another_order=orders, questions=sum(i in place for i in ids),
                valid=bool(sets) and all(v is not None and v <= TOLERANCE for v in sets.values()))


def analyze_folder(folder):
    folder = Path(folder)
    meta = json.loads((folder / "run.json").read_bytes())
    for name in ("raw.jsonl", "allocation.json"):
        assert sha(folder / name) == meta["sha256"][name], f"{name} is not the one of this run"
    raw = [json.loads(line) for line in (folder / "raw.jsonl").read_text().splitlines()]
    results = analyze(raw, json.loads((folder / "allocation.json").read_bytes()), json.loads((folder / "parity.json").read_bytes()),
                      meta["smoke"])
    (folder / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    return results


# ---------------------------------------------------------------- run

def provision():
    """The pinned repository, the models and the pinned training file: (experiments, a1, models, train file, model hashes)."""
    work = Path("/tmp/exp37_" + PIN[:7])
    work.mkdir(exist_ok=True)
    if not (work / ".git").exists():
        run("git", "-C", str(work), "init", "-q")
    run("git", "-C", str(work), "fetch", "-q", "--depth=1", "https://github.com/arnml/qualiusp2026.git", PIN)
    run("git", "-C", str(work), "checkout", "-q", "FETCH_HEAD")
    exp = work / "experiments"
    sys.path[:0] = [str(exp / n) for n in ("exp12_matched_control", "exp25_oracle_bridge", "exp26_answer_control")]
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


class Scorer:
    """Scores (query, passage) pairs with exp26's encoding. A pair already scored by the same weights keeps its score,
    so a condition costs only the pairs that its edit changes, and an untouched pair cannot move."""

    def __init__(self, a1, models, hashes, tok):
        from transformers import AutoModelForSequenceClassification

        self.models, self.hashes, self.tok, self.tokens, self.passes = models, hashes, tok, {}, Counter()
        self.model = AutoModelForSequenceClassification.from_pretrained(str(a1)).eval().to(DEV)

    def load(self, tag):
        from safetensors.torch import load_file

        f = self.models / tag / "model" / "model.safetensors"
        assert sha(f) == self.hashes[tag], f
        missing, unexpected = self.model.load_state_dict({k: v.float() for k, v in load_file(str(f)).items()}, strict=False)
        assert not unexpected and all("position_ids" in k for k in missing)
        self.known = {}

    def length(self, p):
        if p not in self.tokens:
            self.tokens[p] = len(self.tok(p, add_special_tokens=False)["input_ids"])
        return self.tokens[p]

    def __call__(self, pairs):
        import torch
        from exp26_kaggle import batches

        keys = [hashlib.blake2b(f"{len(q)}:{q}{p}".encode(), digest_size=16).digest() for q, p in pairs]
        new = list({k: z for k, z in zip(keys, pairs) if k not in self.known}.items())
        self.passes["asked"] += len(pairs)
        self.passes["computed"] += len(new)
        with torch.inference_mode():
            for mode, idx in batches([len(q) + len(p) for _, (q, p) in new], [self.length(p) for _, (_, p) in new], 128):
                enc = self.tok([new[i][1][0] for i in idx], [new[i][1][1] for i in idx], truncation=mode, max_length=MAX_LENGTH,
                               padding=True, return_tensors="pt")
                z = self.model(**enc.to(DEV)).logits.float().view(-1).cpu().numpy()
                assert np.isfinite(z).all()
                self.known.update((new[i][0], float(v)) for i, v in zip(idx, z, strict=True))
        return np.array([self.known[k] for k in keys])


class NotReproduced(Exception):
    """The picks of the original condition are not those of exp26: no edit is scored."""


def visible(tok, query, passage, name, long):
    """Whether name is still in the query after exp26's truncation of this pair."""
    enc = tok(query, passage, truncation="longest_first" if long else "only_first", max_length=MAX_LENGTH, return_offsets_mapping=True)
    cut = max((b for (_, b), s in zip(enc["offset_mapping"], enc.sequence_ids()) if s == 0), default=0)
    return has(query[:cut], name)


def bridge_seen(scorer, rows, record, picks):
    """For the iterative selector: at the step after it picked the passage of the earlier step, is the bridge (the control
    name under rename_all) in the query paired with the host (injections) or with the later passage (the rest)?
    None: no edit, or that passage was never picked before the last step."""
    from data import chain, paragraphs_of

    out = {c: [None] * len(rows) for c in CONDITIONS}
    for c in CONDITIONS:
        for i, (r, e) in enumerate(zip(rows, record)):
            if "dropped" in e:
                continue
            earlier, p = chain(r)[e["step_from"]], picks[c][i]
            if earlier not in p[:-1]:
                continue
            q, ps = edit(r["question"], paragraphs_of(r)[1], e, c)
            query = " [SEP] ".join([q, *(ps[j] for j in reversed(p[: p.index(earlier) + 1]))])
            target = ps[e["host" if c.startswith("inject") else "later"]]
            name = e["control" if c == "rename_all" else "bridge"]
            out[c][i] = visible(scorer.tok, query, target, name, scorer.length(target) > LONG)
    return out


def select(name, score, rows, record, gate=None):
    """Picks, in order, of one selector under every condition; None for a question without edits.

    For the iterative selector, also the top k of its first step: the same weights without any pick in the query. It is free,
    because every one of these pairs is already scored.
    """
    import exp25_kaggle as x
    from data import paragraphs_of

    procedures = dict(picks=lambda r, t, p: [r["p"][j] for j in p], first_step=None) if name == "iterative" else dict(picks=None)
    out = {k: {c: [None] * len(rows) for c in CONDITIONS} for k in procedures}
    for c in CONDITIONS:
        at = [i for i, e in enumerate(record) if c == "original" or "dropped" not in e]
        data = []
        for i in at:
            q, p = edit(rows[i]["question"], paragraphs_of(rows[i])[1], record[i], c)
            data.append(dict(q=q, p=p, chain=record[i]["chain"]))
        for k, context in procedures.items():
            for i, v in zip(at, x.greedy(score, data, context) if context else x.one_pass(score, data), strict=True):
                out[k][c][i] = [int(j) for j in v]
        if c == "original" and gate and not gate(out["picks"][c]):
            raise NotReproduced(out["picks"][c])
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
        run(sys.executable, "-m", "pip", "install", "-q", "transformers==5.24.1")  # as in exp19, exp25 and exp26
    import torch
    import transformers
    from transformers import AutoTokenizer

    assert DEV != "cuda" or torch.cuda.is_available(), "turn the GPU on"
    started = time.time()
    exp, a1, models, file, hashes = provision()
    import exp25_kaggle as x

    out = Path(OUT + ("_smoke" if a.smoke else ""))
    out.mkdir(parents=True, exist_ok=True)
    with open(file, encoding="utf8") as fh:
        everything = [json.loads(line) for line in fh]
    fit, rows, record = choose(everything, x, exp)
    fitted = {r["id"] for r in fit}
    pool = name_pool([r for r in everything if r["id"] not in fitted])
    record = [r | design(row, pool) for r, row in zip(record, rows, strict=True)]
    seeds = SEEDS
    print("questions", len(rows), dict(Counter(r["hops"] for r in record)), "groups", len({r["group"] for r in record}),
          "dropped", dict(Counter((r["dropped"], r["hops"]) for r in record if "dropped" in r)), flush=True)
    if a.smoke:  # spread over the hop counts, which the ids sort
        seeds, every = SEEDS[:1], slice(None, None, max(1, len(rows) // 48))
        rows, record = rows[every], record[every]
    (out / "allocation.json").write_text(json.dumps(record) + "\n")
    scorer = Scorer(a1, models, hashes, AutoTokenizer.from_pretrained(str(a1)))
    script = Path(__file__) if "__file__" in globals() else None
    raw, failures = [], {}

    def save(extra=()):
        """After every model, so that a crash leaves a folder that --analyze can read."""
        parity = check_parity([*raw, *extra], record, exp)
        (out / "parity.json").write_text(json.dumps(parity, indent=1) + "\n")
        meta = dict(pin=PIN, smoke=a.smoke, seeds=list(seeds), start=started, end=time.time(), passes=dict(scorer.passes), failures=failures,
                    versions=[sys.version.split()[0], torch.__version__, transformers.__version__, np.__version__],
                    gpu=torch.cuda.get_device_name(0) if DEV == "cuda" else "none",
                    edited_hosts_over_the_limit=sum(scorer.length(p) > LONG for p in hosts),
                    sha256={n: sha(out / n) for n in ("raw.jsonl", "allocation.json")},
                    script_sha256=sha(script) if script and script.exists() else None)
        (out / "run.json").write_text(json.dumps(meta, indent=1) + "\n")
        return parity

    from data import paragraphs_of

    hosts = [edit(r["question"], paragraphs_of(r)[1], e, c)[1][e["host"]] for r, e in zip(rows, record) if "dropped" not in e
             for c in ("inject_bridge", "inject_control")]
    stopped = []  # the model that failed parity, if one did
    with (out / "raw.jsonl").open("w") as fh:
        for s in seeds:
            for name, tag in MODELS.items():
                if stopped:
                    break
                t0, before = time.time(), Counter(scorer.passes)
                try:
                    scorer.load(f"{tag}_s{s}")
                    def gate(picks, name=name, s=s):
                        return check_parity([dict(model=name, seed=s, picks=dict(original=picks))], record, exp)["valid"]

                    z = dict(model=name, seed=s, **select(name, scorer, rows, record, None if a.smoke else gate))
                    if name == "iterative":
                        z["seen"] = bridge_seen(scorer, rows, record, z["picks"])
                except NotReproduced as stop:
                    stopped.append(dict(model=name, seed=s, picks=dict(original=stop.args[0])))
                    failures[f"{name}_s{s}"] = "parity: the original picks are not those of exp26"
                    print("STOPPED", name, "seed", s, failures[f"{name}_s{s}"], flush=True)
                except Exception:  # noqa: BLE001 - keep the other models; a missing one makes the analysis "incomplete"
                    failures[f"{name}_s{s}"] = traceback.format_exc()
                    print("FAILED", name, "seed", s, failures[f"{name}_s{s}"], flush=True)
                else:
                    z.update(seconds=round(time.time() - t0, 1), passes=dict(scorer.passes - before))
                    raw.append(z)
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
