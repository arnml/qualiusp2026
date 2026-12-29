"""Experiment 25 (stage 1 of the pilot): ceiling of an ideal bridge, with the current selectors. No training.

One self-contained Kaggle script. It fetches the repository at a pinned commit (for the exp12 encoding code, the
split ids and the exp19 model hashes), the pinned MuSiQue training file, and scores the Sel-Question and
Sel-Evidence selectors of exp19 (seeds 0 to 2) from the dataset arnmoya/exp21-selector-models.

The rules are in PROTOCOL.md. Outputs, in /kaggle/working/exp25_<pin>: allocation.json, raw.jsonl,
results.json, run.json.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PIN = "5971a8b4ee74fe56bf17c2f67e4ab9fdbf93b283"
TRAIN_NAME = "musique_ans_v1.0_train.jsonl"
TRAIN_SHA = "83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a"
TRAIN_URL = "https://huggingface.co/datasets/bdsaglam/musique/resolve/22873a405dd809893b22ada0b499299fb612d2df/" + TRAIN_NAME
A1_SHA = "605c986eb9a9a82b10ac43c43c77b2a0f976c04c7ed40f21cc66f2a5b19d950d"
SEEDS = (0, 1, 2)
CONDITIONS = ("q_only", "q_bridge", "e_bridge", "e_gold", "e_iter")
PRIMARY = ("e_bridge", "q_only")
MARGIN = 0.03
DRAWS, BOOT_SEED = 10000, 25


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(*args):
    subprocess.run(args, check=True)


# ---------------------------------------------------------------- questions

def linked_groups(rows):
    """Group index per row: questions that share a subquestion, directly or through others."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in rows:
        d = r["question_decomposition"]
        for z in d[1:]:
            parent[find(z["id"])] = find(d[0]["id"])
    names = {}
    return [names.setdefault(find(r["question_decomposition"][0]["id"]), len(names)) for r in rows]


def select(rows, repo_experiments):
    """3 and 4 hop training questions not linked to the 1,000 fitted ones and not in the exp13 or exp19 sets."""
    exp = Path(repo_experiments)
    load = lambda name: json.loads((exp / name).read_bytes())
    pool = load("exp12_matched_control/split_ids.json")["train"]
    fit = [pool[i] for i in np.random.default_rng(9).permutation(len(pool))[:1000]]  # as in exp19 prepare.py
    by = {r["id"]: r for r in rows}
    fitted = {z["id"] for i in fit for z in by[i]["question_decomposition"]}
    read = {i for v in load("exp13_cascade/split_ids.json").values() for i in v}
    read |= {i for i, _ in load("exp19_evidence_controls/allocation.json")["test"]}
    out = []
    for r in rows:
        d = r["question_decomposition"]
        if len(d) not in (3, 4) or r["id"] in read or {z["id"] for z in d} & fitted:
            continue
        if len({z["paragraph_support_idx"] for z in d}) != len(d) or len(r["paragraphs"]) != 20:
            continue
        out.append(r)
    return sorted(out, key=lambda r: r["id"])


def bridges(decomposition):
    """For each hop, the annotated answers of the earlier subquestions that its text refers to (#1, #2, ...)."""
    out = []
    for t, d in enumerate(decomposition):
        refs = sorted({int(x) for x in re.findall(r"#(\d+)", d["question"])})
        assert all(1 <= j <= t for j in refs), (decomposition, t)
        out.append([decomposition[j - 1]["answer"] for j in refs])
    return out


# ---------------------------------------------------------------- selection

def best(scores, candidates):
    return min(zip(candidates, scores), key=lambda x: (-x[1], x[0]))[0]


def rank_all(score, rows, contexts, candidates):
    """contexts: the strings placed after the question, per row, oldest first. Returns one score list per row."""
    pairs = [(" [SEP] ".join([r["q"], *reversed(c)]), r["p"][j]) for r, c, pool in zip(rows, contexts, candidates) for j in pool]
    z, out, k = score(pairs), [], 0
    for pool in candidates:
        out.append(z[k : k + len(pool)])
        k += len(pool)
    return out


def greedy(score, rows, context_at):
    """k greedy steps, k = number of hops. context_at(row, step, picked) gives the strings after the question."""
    picked = [[] for _ in rows]
    for t in range(max(len(r["chain"]) for r in rows)):
        live = [i for i, r in enumerate(rows) if t < len(r["chain"])]
        sub = [rows[i] for i in live]
        pools = [[j for j in range(len(rows[i]["p"])) if j not in picked[i]] for i in live]
        scores = rank_all(score, sub, [context_at(rows[i], t, picked[i]) for i in live], pools)
        for i, s, pool in zip(live, scores, pools):
            picked[i].append(best(s, pool))
    return picked


def one_pass(score, rows):
    pools = [list(range(len(r["p"]))) for r in rows]
    scores = rank_all(score, rows, [[]] * len(rows), pools)
    return [sorted(pool, key=lambda j: (-s[j], j))[: len(r["chain"])] for r, s, pool in zip(rows, scores, pools)]


def exact(rows, picked):
    return [int(set(p) == set(r["chain"])) for r, p in zip(rows, picked)]


def per_hop(score, rows, context_at):
    """Top-1 accuracy at every hop that refers to an earlier one, earlier supports removed from the candidates."""
    steps = [(i, t) for i, r in enumerate(rows) for t in range(len(r["chain"])) if r["names"][t]]
    sub = [rows[i] for i, _ in steps]
    pools = [[j for j in range(len(rows[i]["p"])) if j not in rows[i]["chain"][:t]] for i, t in steps]
    scores = rank_all(score, sub, [context_at(rows[i], t) for i, t in steps], pools)
    hits = [[] for _ in rows]
    for (i, t), s, pool in zip(steps, scores, pools):
        hits[i].append(int(best(s, pool) == rows[i]["chain"][t]))
    return hits


def records(rows, score_q, score_e):
    """All conditions for one seed."""
    names = lambda r, t: r["names"][t]
    gold = lambda r, t: [r["p"][j] for j in r["chain"][:t]]
    nothing = lambda r, t: []
    sets = dict(
        q_only=one_pass(score_q, rows),
        q_bridge=greedy(score_q, rows, lambda r, t, p: names(r, t)),
        e_bridge=greedy(score_e, rows, lambda r, t, p: names(r, t)),
        e_gold=greedy(score_e, rows, lambda r, t, p: gold(r, t)),
        e_iter=greedy(score_e, rows, lambda r, t, p: [r["p"][j] for j in p]),
    )
    out = {k: exact(rows, v) for k, v in sets.items()}
    out["hop"] = dict(q_only=per_hop(score_q, rows, nothing), q_bridge=per_hop(score_q, rows, names),
                      e_only=per_hop(score_e, rows, nothing), e_bridge=per_hop(score_e, rows, names),
                      e_gold=per_hop(score_e, rows, gold))
    return out


# ---------------------------------------------------------------- analysis

def icc(d, g):
    """One-way ANOVA intraclass correlation of d within groups g, floored at 0."""
    n = np.bincount(g).astype(float)
    k, total = len(n), len(d)
    means = np.bincount(g, d) / n
    between = (n * (means - d.mean()) ** 2).sum() / (k - 1)
    within = ((d - means[g]) ** 2).sum() / (total - k)
    n0 = (total - (n**2).sum() / total) / (k - 1)
    den = between + (n0 - 1) * within
    return max(0.0, float((between - within) / den)) if den > 0 else 0.0


def interval(d, g):
    """Mean of d and its 95% interval, resampling linked groups."""
    u, g = np.unique(g, return_inverse=True)
    draws = np.random.default_rng(BOOT_SEED).integers(0, len(u), (DRAWS, len(u)))
    b = np.bincount(g, d, len(u))[draws].sum(1) / np.bincount(g, minlength=len(u))[draws].sum(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(n=int(len(d)), groups=int(len(u)), mean=float(d.mean()), ci=[float(lo), float(hi)])


def decide(x):
    if x["mean"] >= MARGIN and x["ci"][0] > 0:
        return "go on"
    if x["mean"] >= MARGIN:
        return "inconclusive"
    return "stop"


def analyze(raw, group, hops):
    """raw[seed] is the output of records(); group and hops are per question."""
    group, hops = np.asarray(group), np.asarray(hops)
    seeds = sorted(raw)
    mean = {c: np.mean([raw[s][c] for s in seeds], 0) for c in CONDITIONS}
    contrasts = [PRIMARY, ("q_bridge", "q_only"), ("e_gold", "q_only"), ("e_iter", "q_only"), ("e_bridge", "e_iter")]
    out = dict(exact_set={}, contrasts={}, per_seed={}, per_hop_top1={}, pilot_noise={})
    for name, mask in (("all", hops > 0), ("3hop", hops == 3), ("4hop", hops == 4)):
        if not mask.any():
            continue
        out["exact_set"][name] = {c: float(mean[c][mask].mean()) for c in CONDITIONS}
        out["contrasts"][name] = {f"{a}-{b}": interval((mean[a] - mean[b])[mask], group[mask]) for a, b in contrasts}
    for a, b in contrasts:
        out["per_seed"][f"{a}-{b}"] = [float(np.mean(np.array(raw[s][a]) - np.array(raw[s][b]))) for s in seeds]
    for c in raw[seeds[0]]["hop"]:
        flat = [x for s in seeds for q in raw[s]["hop"][c] for x in q]
        out["per_hop_top1"][c] = float(np.mean(flat))
    # What these groups imply for the pilot, which compares two seeds of two newly trained arms
    _, g = np.unique(group, return_inverse=True)
    sizes = np.bincount(g).astype(float)
    for a, b in (PRIMARY, ("e_iter", "q_only")):
        d = np.mean([np.array(raw[s][a], float) - np.array(raw[s][b], float) for s in seeds[:2]], 0)
        rho, sd = icc(d, g), float(d.std())
        se = sd * np.sqrt((sizes * (1 + (sizes - 1) * rho)).sum()) / sizes.sum()
        out["pilot_noise"][f"{a}-{b}"] = dict(sd=sd, icc=rho, se=float(se), detectable_80=float(2.8 * se))
    out["decision"] = decide(out["contrasts"]["all"]["-".join(PRIMARY)])
    return out


# ---------------------------------------------------------------- run

def main():
    run(sys.executable, "-m", "pip", "install", "-q", "transformers==5.24.1")  # as in exp19
    import torch
    import transformers
    from safetensors.torch import load_file
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    assert torch.cuda.is_available(), "turn the GPU on"
    started = time.time()
    a1 = next(Path("/kaggle/input").rglob("a1/model.safetensors")).parent
    models = a1.parent / "models"
    assert sha(a1 / "model.safetensors") == A1_SHA
    out = Path("/kaggle/working") / ("exp25_" + PIN[:7])
    out.mkdir(exist_ok=True)
    work = Path("/tmp/exp25_" + PIN[:7])
    work.mkdir(exist_ok=True)
    if not (work / ".git").exists():
        run("git", "-C", str(work), "init", "-q")
    run("git", "-C", str(work), "fetch", "-q", "--depth=1", "https://github.com/arnml/qualiusp2026.git", PIN)
    run("git", "-C", str(work), "checkout", "-q", "FETCH_HEAD")
    exp = work / "experiments"
    sys.path.insert(0, str(exp / "exp12_matched_control"))
    from data import chain, encode, paragraphs_of

    train = Path("/tmp") / TRAIN_NAME
    if not train.exists() or sha(train) != TRAIN_SHA:
        run("curl", "-fsSL", "--retry", "3", "-o", str(train), TRAIN_URL)
    assert sha(train) == TRAIN_SHA
    with train.open(encoding="utf8") as fh:
        chosen = select([json.loads(x) for x in fh], exp)
    group = linked_groups(chosen)
    hops = [len(r["question_decomposition"]) for r in chosen]
    size = Counter(group)
    print("questions", len(chosen), dict(Counter(hops)), "groups", len(size), "largest", size.most_common(1)[0][1])
    assert 900 < len(chosen) <= 1156, "the selection differs from the registered one"
    (out / "allocation.json").write_text(json.dumps([[r["id"], g] for r, g in zip(chosen, group)]) + "\n")
    rows = [dict(q=r["question"], p=paragraphs_of(r)[1], chain=chain(r), names=bridges(r["question_decomposition"])) for r in chosen]

    hashes = json.loads((exp / "exp19_evidence_controls/results/run.json").read_bytes())["hashes"]
    tok = AutoTokenizer.from_pretrained(str(a1))
    model = AutoModelForSequenceClassification.from_pretrained(str(a1)).eval().cuda()

    def weights(tag):
        f = models / tag / "model" / "model.safetensors"
        assert sha(f) == hashes[tag], f
        return {k: v.float() for k, v in load_file(str(f)).items()}

    @torch.inference_mode()
    def score_with(state, pairs, batch=128):
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert not unexpected and all("position_ids" in k for k in missing)
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        scores = np.empty(len(pairs))
        for s in range(0, len(order), batch):
            idx = order[s : s + batch]
            enc = encode(tok, [pairs[i][0] for i in idx], [pairs[i][1] for i in idx]).to("cuda")
            scores[idx] = model(**enc).logits.float().view(-1).cpu().numpy()
        assert np.isfinite(scores).all()
        return scores

    raw = {}
    with (out / "raw.jsonl").open("w") as fh:
        for s in SEEDS:
            q, e = weights(f"question_only_s{s}"), weights(f"evidence_s{s}")
            raw[s] = records(rows, lambda p: score_with(q, p), lambda p: score_with(e, p))
            fh.write(json.dumps(dict(seed=s, **raw[s])) + "\n")
            fh.flush()
            print("scored seed", s, round(time.time() - started), "s", flush=True)
    results = analyze(raw, group, hops)
    (out / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    meta = dict(pin=PIN, versions=[sys.version.split()[0], torch.__version__, transformers.__version__, np.__version__],
                gpu=torch.cuda.get_device_name(0), start=started, end=time.time(), raw_sha256=sha(out / "raw.jsonl"),
                script_sha256=sha(__file__) if "__file__" in globals() and Path(__file__).exists() else None)
    (out / "run.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(results, indent=1))
    print("DECISION", results["decision"])


if __name__ == "__main__":
    main()
