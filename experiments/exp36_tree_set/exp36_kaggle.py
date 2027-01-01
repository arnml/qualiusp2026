"""Experiment 36: a question-rooted tree set model for MuSiQue evidence selection (screen).

Each candidate passage is encoded once with the question. Root potentials r_j and directed passage-to-passage
potentials A_ij are read from those cached encodings, and a set S of k passages is scored by the sum over all trees
that hang from the question and span S (Matrix-Tree theorem):

    L_jj = r_j + sum_{i in S, i != j} A_ij,   L_ij = -A_ij,   score(S) = log det L(S),   P(S) = det L(S) / sum_{|S'|=k} det L(S')

Arms with the same encoder recipe, questions, seeds and epochs: tree, nocycle, pairsum, unary, chain. Comparators, not trained
here: Sel-Evidence (iterative greedy) and Sel-Question (one shot) of exp19.

One Kaggle script; the rules are in PROTOCOL.md. It fetches the repository at a pinned commit for the exp12, exp25 and
exp26 code, the split ids and the model hashes. Outputs, in /kaggle/working/exp36: allocation.json, raw.jsonl,
potentials_*.npz, models/, parity.json, run.json, results.json.

    python exp36_kaggle.py                  # the registered run
    python exp36_kaggle.py --smoke          # a few questions, one seed, no decision (or set SMOKE = True below)
    python exp36_kaggle.py --analyze DIR    # CPU, numpy only: recompute results.json from the saved files
"""
import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from collections import Counter
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

SMOKE = False  # Kaggle passes no arguments: set True and push to another kernel id for the smoke run

PIN = "746cac66a6ccbb5db2f1d3fb577b2ca5f9e0916e"
DEV = "cuda"
OUT = "/kaggle/working/exp36"
SEEDS = (0, 1, 2)
ARMS = ("tree", "nocycle", "pairsum", "unary", "chain")
COMPARATORS = ("sel_evidence_iter", "sel_question_1shot")
SIZES = (2, 3, 4)

# recipe: exp12's (AdamW, 2e-5, decay 0.01, 10% warmup, linear decay, clip 1.0), plus one rate for the new matrices
LR, HEAD_LR, WEIGHT_DECAY, WARMUP, CLIP = 2e-5, 1e-3, 0.01, 0.1, 1.0
DIM, RANK, SCALE = 64, 16, 5.0
LONG, MAX_LENGTH = 508, 512  # exp26's pair-by-pair truncation

# evaluation questions
TWO_HOP, MAX_GROUP = 1156, 10

# analysis
CONTRASTS = (("tree", "sel_evidence_iter"), ("tree", "pairsum"), ("tree", "chain"), ("tree", "nocycle"),
             ("tree", "unary"))  # one Holm family
SECONDARY = (("nocycle", "chain"), ("nocycle", "sel_evidence_iter"), ("pairsum", "unary"), ("chain", "unary"), ("chain", "sel_evidence_iter"), ("unary", "sel_question_1shot"),
             ("tree", "sel_question_1shot"), ("sel_evidence_iter", "sel_question_1shot"))
NONINFERIORITY, MIN_GAIN, KILL, ALPHA, TOLERANCE = 0.03, 0.02, 0.05, 0.05, 0.005
DRAWS, FLIPS, BOOT_SEED = 10_000, 100_000, 36


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(*args):
    subprocess.run(args, check=True)


# ---------------------------------------------------------------- the set models: numpy or torch, one question at a time
# root: (n,) log r_j.   edge: (n, n) log A_ij, parent i -> child j; the diagonal must be finite and is never used.

def lib(x):
    return np if isinstance(x, np.ndarray) else sys.modules["torch"]


def lse(x):
    """log sum exp over the last axis."""
    top = lib(x).amax(x, -1)
    return top + lib(x).log(lib(x).exp(x - top[..., None]).sum(-1))


@lru_cache(None)
def subsets(n, k):
    """All k-subsets of range(n) in lexicographic order, and the position of each."""
    s = list(combinations(range(n), k))
    return np.array(s, dtype=np.int64).reshape(-1, k), {t: i for i, t in enumerate(s)}


@lru_cache(None)
def without(n, k):
    """without(n, k)[s, a]: position, among the (k-1)-subsets, of subset s with its a-th member removed."""
    small = subsets(n, k - 1)[1]
    return np.array([[small[t[:a] + t[a + 1:]] for a in range(k)] for t in subsets(n, k)[1]], dtype=np.int64)


@lru_cache(None)
def _on(name, n, k, device):
    import torch

    return torch.as_tensor(subsets(n, k)[0] if name == "subsets" else without(n, k), device=device)


def table(name, n, k, like):
    if isinstance(like, np.ndarray):
        return subsets(n, k)[0] if name == "subsets" else without(n, k)
    return _on(name, n, k, str(like.device))


def tree_scores(root, edge, s):
    """log det L(S) for every row of s, by eliminating one passage at a time in log space.

    Removing v hands its role as parent to its own possible parents, so every update is a sum of positive terms (GTH
    elimination). Nothing is subtracted, so nothing cancels when the potentials span many orders of magnitude, which
    a plain slogdet in 32 bits does not guarantee.
    """
    add, k = lib(root).logaddexp, s.shape[1]
    r = [root[s[:, a]] for a in range(k)]
    e = {(a, b): edge[s[:, a], s[:, b]] for a in range(k) for b in range(k) if a != b}
    total = 0.0
    for v in range(k - 1, -1, -1):
        pivot = r[v]
        for i in range(v):
            pivot = add(pivot, e[i, v])
        total = total + pivot
        r_next, e_next = list(r), dict(e)
        for j in range(v):
            share = e[v, j] - pivot
            r_next[j] = add(r[j], share + r[v])
            for i in range(v):
                if i != j:
                    e_next[i, j] = add(e[i, j], share + e[i, v])
        r, e = r_next, e_next
    return total


def pairsum_scores(root, edge, s):
    """Sum of the unary terms and of one symmetric term per pair, (edge_ij + edge_ji) / 2."""
    k = s.shape[1]
    total = root[s].sum(-1)
    for a in range(k):
        for b in range(a):
            total = total + (edge[s[:, a], s[:, b]] + edge[s[:, b], s[:, a]]) / 2
    return total


def nocycle_scores(root, edge, s):
    """Every member takes its own parent, the question or another member, and cycles are allowed: the log of the product
    of the diagonal of L(S). The same potentials as the tree; only the Matrix-Tree determinant is taken away.
    """
    add, k = lib(root).logaddexp, s.shape[1]
    total = 0.0
    for j in range(k):
        own = root[s[:, j]]
        for i in range(k):
            if i != j:
                own = add(own, edge[s[:, i], s[:, j]])
        total = total + own
    return total


def unary_scores(root, edge, s):
    return root[s].sum(-1)


def chain_logp(root, edge, top):
    """{k: log P(S) for every k-subset, k <= top} when passages are drawn one at a time without replacement with

        score(j | picked) = log(r_j + sum_{i in picked} A_ij), softmax over the passages not yet picked.

    P(S) sums over all orders of S, exactly, by dynamic programming over subsets.
    """
    xp, n = lib(root), len(root)
    reached = {1: root - lse(root)}  # one-element subsets, in order
    for k in range(2, top + 1):
        t, s, back = (table(*a, root) for a in (("subsets", n, k - 1), ("subsets", n, k), ("without", n, k)))
        step = xp.logaddexp(root[None], edge[t[:, 0]])
        for a in range(1, k - 1):
            step = xp.logaddexp(step, edge[t[:, a]])
        taken = (t[:, :, None] == (np.arange(n) if xp is np else xp.arange(n, device=root.device))).any(1)
        step = xp.where(taken, xp.full_like(step, -1e9), step)
        step = step - lse(step)[:, None]
        reached[k] = lse(reached[k - 1][back] + step[back, s])
    return reached


SCORES = dict(tree=tree_scores, nocycle=nocycle_scores, pairsum=pairsum_scores, unary=unary_scores)


def set_scores(arm, root, edge, sizes):
    """{k: one score per k-subset}. exp(score) need not sum to one (it does for chain)."""
    if arm == "chain":
        every = chain_logp(root, edge, max(sizes))
        return {k: every[k] for k in sizes}
    return {k: SCORES[arm](root, edge, table("subsets", len(root), k, root)) for k in sizes}


def log_p(arm, root, edge, gold):
    """log P(gold) among all sets of its size. gold: a sorted tuple, no order of hops."""
    k = len(gold)
    score = set_scores(arm, root, edge, (k,))[k]
    return score[subsets(len(root), k)[1][gold]] - lse(score)


def decode(arm, root, edge, gold):
    """Exact best set of each size, its score, the log normaliser of each size, log P(gold). numpy, 64 bits."""
    root, edge = np.asarray(root, float), np.asarray(edge, float)
    score = set_scores(arm, root, edge, SIZES)
    top = {k: int(np.argmax(v)) for k, v in score.items()}
    k = len(gold)
    return dict(sets=[subsets(len(root), k)[0][top[k]].tolist() for k in SIZES], best=[float(score[k][top[k]]) for k in SIZES],
                logz=[float(lse(score[k])) for k in SIZES],
                logp_gold=float(score[k][subsets(len(root), k)[1][gold]] - lse(score[k])))


# ---------------------------------------------------------------- questions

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
    kept = [r for r in fit if len(set(chain(r))) in SIZES and len(r["paragraphs"]) >= 5]
    return kept, rows, record


# ---------------------------------------------------------------- the model

def build_model(a1, arm, seed):
    import torch
    from torch import nn
    from transformers import AutoModelForSequenceClassification

    class SetModel(nn.Module):
        def __init__(self, base):
            super().__init__()
            width = base.config.hidden_size
            self.bert, self.dropout, self.arm = base.bert, base.dropout, arm
            w, w0 = base.classifier.weight.detach()[0].clone(), base.classifier.bias.detach()[0].clone()
            # Every arm draws the same new matrices, so arms of one seed start equal.
            # Start: A_ij = r_j exp(SCALE (maxsim - 1)), so an unlinked set is ranked as A1 ranks its members.
            # pairsum has no normalisation between root and edge, so its edge starts from the link alone.
            share = 0.0 if arm == "pairsum" else 1.0
            self.w, self.w0 = nn.Parameter(w), nn.Parameter(w0)
            self.c, self.c0 = nn.Parameter(share * w), nn.Parameter(share * w0)
            self.proj = nn.Parameter(torch.randn(width, DIM) / DIM**0.5)
            self.u, self.v = nn.Parameter(torch.randn(width, RANK) / width**0.5), nn.Parameter(torch.zeros(width, RANK))
            self.log_scale = nn.Parameter(torch.tensor(math.log(SCALE)))

        def groups(self):
            new = [self.proj, self.u, self.v, self.log_scale]
            ids = {id(p) for p in new}
            return [dict(params=[p for p in self.parameters() if id(p) not in ids], lr=LR), dict(params=new, lr=HEAD_LR)]

        def encode(self, pairs, chunk, amp):
            """Encoding of each (ids, types) pair, once: its summary vector and its projected passage tokens."""
            order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]))
            cls, tokens = [None] * len(pairs), [None] * len(pairs)
            for at in range(0, len(order), chunk):
                idx = order[at : at + chunk]
                lengths = torch.tensor([len(pairs[i][0]) for i in idx])
                pad = lambda f: nn.utils.rnn.pad_sequence([torch.tensor(pairs[i][f]) for i in idx], batch_first=True)
                ids, types = pad(0), pad(1)
                where = torch.arange(ids.shape[1])[None]
                mask = (where < lengths[:, None]).long()
                passage = (types == 1) & (where < lengths[:, None] - 1)  # not the question, not the last [SEP]
                with torch.autocast(DEV, dtype=torch.float16, enabled=amp):
                    o = self.bert(input_ids=ids.to(DEV), attention_mask=mask.to(DEV), token_type_ids=types.to(DEV))
                pooled, hidden = self.dropout(o.pooler_output).float(), o.last_hidden_state.float()
                if self.arm != "unary":
                    flat = nn.functional.normalize(hidden[passage.to(DEV)] @ self.proj, dim=-1)
                    parts = flat.split(passage.sum(1).tolist())
                for m, i in enumerate(idx):
                    cls[i] = pooled[m]
                    if self.arm != "unary":
                        tokens[i] = parts[m]
            return torch.stack(cls), tokens

        def potentials(self, cls, tokens):
            """Root and edge log potentials of one question from its cached encodings."""
            root = cls @ self.w + self.w0
            if self.arm == "unary":
                return root, root.new_zeros(len(root), len(root))
            link = self.log_scale.exp() * (maxsim(tokens) - 1) + (cls @ self.u) @ (cls @ self.v).T
            return root, link + cls @ self.c + self.c0

    torch.manual_seed(seed)
    base = AutoModelForSequenceClassification.from_pretrained(str(a1))
    assert base.config.model_type == "bert" and base.classifier.weight.shape[0] == 1
    return SetModel(base.float()).to(DEV)


def maxsim(tokens):
    """(n, n): mean over the tokens of passage i of the largest cosine with a token of passage j."""
    import torch

    n, sizes = len(tokens), torch.tensor([len(t) for t in tokens], device=tokens[0].device)
    assert all(len(t) for t in tokens)
    flat, wide = torch.cat(tokens), torch.nn.utils.rnn.pad_sequence(tokens, batch_first=True)
    empty = torch.arange(wide.shape[1], device=flat.device)[None] >= sizes[:, None]
    sim = (flat @ wide.reshape(-1, wide.shape[-1]).T).view(len(flat), n, -1).masked_fill(empty[None], -2.0)
    owner = torch.repeat_interleave(torch.arange(n, device=flat.device), sizes, output_size=len(flat))
    return torch.zeros(n, n, device=flat.device).index_add(0, owner, sim.max(-1).values) / sizes[:, None]


def tokenize(tok, rows):
    """Per question, the (ids, types) of its 20 question-passage pairs, each truncated by exp26's rule."""
    from data import chain, paragraphs_of

    out = []
    for r in rows:
        pairs = []
        for p in paragraphs_of(r)[1]:
            mode = "longest_first" if len(tok(p, add_special_tokens=False)["input_ids"]) > LONG else "only_first"
            e = tok(r["question"], p, truncation=mode, max_length=MAX_LENGTH)
            pairs.append((e["input_ids"], e["token_type_ids"]))
        out.append(dict(pairs=pairs, gold=tuple(sorted(set(chain(r))))))
    return out


def train(model, data, seed, a):
    """-log P(gold set). One optimiser step every a.step_questions questions, a.micro_questions per backward pass."""
    import torch

    opt = torch.optim.AdamW(model.groups(), lr=LR, weight_decay=WEIGHT_DECAY)
    per_epoch = math.ceil(len(data) / a.step_questions)
    total = per_epoch * a.epochs
    warm = max(1, int(WARMUP * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (total - s) / max(1, total - warm)))
    scaler = torch.amp.GradScaler(DEV, enabled=a.amp)
    model.train()
    shuffle, curve, t0 = random.Random(seed), [], time.time()
    for _ in range(a.epochs):
        order = list(range(len(data)))
        shuffle.shuffle(order)
        for at in range(0, len(order), a.step_questions):
            batch, value = order[at : at + a.step_questions], 0.0
            for m in range(0, len(batch), a.micro_questions):
                qs = [data[i] for i in batch[m : m + a.micro_questions]]
                loss = sum(-log_p(model.arm, *z, q["gold"]) for q, z in zip(qs, question_potentials(model, qs, 16, a.amp))) / len(batch)
                scaler.scale(loss).backward()
                value += float(loss.detach())
            assert math.isfinite(value), "the loss is not finite"
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad(set_to_none=True)
            curve.append(round(value, 4))
            if len(curve) % 50 == 0:
                print(f"  step {len(curve)}/{total} loss {np.mean(curve[-50:]):.3f} {(time.time() - t0) / 60:.1f} min", flush=True)
    return curve


def question_potentials(model, qs, chunk, amp):
    """Encodes the pairs of several questions together (batches of similar length), then reads each question's potentials."""
    cls, tokens = model.encode([p for q in qs for p in q["pairs"]], chunk, amp)
    at = 0
    for q in qs:
        n = len(q["pairs"])
        yield model.potentials(cls[at : at + n], tokens[at : at + n])
        at += n


def predict(model, data, amp, block=32):
    """Root and edge potentials of every question, as numpy arrays."""
    import torch

    model.eval()
    out = []
    with torch.inference_mode():
        for at in range(0, len(data), block):
            out += [(r.cpu().numpy(), e.cpu().numpy()) for r, e in question_potentials(model, data[at : at + block], 128, amp)]
    assert all(np.isfinite(r).all() and np.isfinite(e).all() for r, e in out)
    return out


# ---------------------------------------------------------------- analysis (numpy only, from the saved files)

def interval(d, g, seeds_too=None):
    """Mean of d, 95% interval over linked groups. d: one value per question.

    seeds_too: seeds x questions. Then seeds are resampled as well (three seeds understate the variance of new fits).
    """
    u, g = np.unique(g, return_inverse=True)
    rng = np.random.default_rng(BOOT_SEED)
    sums = np.stack([np.bincount(g, x, len(u)) for x in (d[None] if seeds_too is None else seeds_too)])
    size, out = np.bincount(g, minlength=len(u)), []
    for at in range(0, DRAWS, 1000):
        pick = rng.integers(0, len(u), (min(1000, DRAWS - at), len(u)))
        if seeds_too is None:
            top = sums[0][pick].sum(1)
        else:
            which = rng.integers(0, len(sums), (len(pick), len(sums)))
            top = sum(sums[which[:, [s]], pick].sum(1) for s in range(len(sums))) / len(sums)
        out.append(top / size[pick].sum(1))
    lo, hi = np.percentile(np.concatenate(out), [2.5, 97.5])
    return dict(n=int(len(d)), groups=int(len(u)), mean=float(d.mean()), ci=[float(lo), float(hi)])


def sign_flip(d, g, shift=0.0, two_sided=True):
    """p of mean(d) = -shift when the sign of (d + shift) is flipped for whole linked groups at once."""
    _, g = np.unique(g, return_inverse=True)
    s = np.bincount(g, d + shift)
    seen, rng, count = s.sum(), np.random.default_rng(BOOT_SEED), 0
    for _ in range(FLIPS // 5000):
        z = (rng.integers(0, 2, (5000, len(s))) * 2.0 - 1) @ s
        count += int((np.abs(z) >= abs(seen) - 1e-9).sum() if two_sided else (z >= seen - 1e-9).sum())
    return (1 + count) / (1 + FLIPS // 5000 * 5000)


def holm(p):
    """Holm-adjusted p values of a dict."""
    out, top = {}, 0.0
    for i, k in enumerate(sorted(p, key=p.get)):
        top = max(top, min(1.0, (len(p) - i) * p[k]))
        out[k] = top
    return out


def size_bias(logz, k, ridge=1e-3):
    """b for sizes SIZES (b of the first is 0) maximising sum log softmax(logz + b)[k], by damped Newton."""
    logz, y = np.asarray(logz, float), np.array([SIZES.index(v) for v in k])
    hot = np.eye(len(SIZES))[y]

    def value(b):
        z = logz + np.r_[0.0, b]
        return float((z[np.arange(len(y)), y] - lse(z)).sum() - 0.5 * ridge * b @ b)

    count = np.maximum(hot.sum(0), 0.5)
    b = np.log(count / count[0])[1:] - (logz[:, 1:] - logz[:, :1]).mean(0)
    for _ in range(100):
        z = logz + np.r_[0.0, b]
        p = np.exp(z - lse(z)[:, None])
        grad = (hot - p).sum(0)[1:] - ridge * b
        hess = (np.diag(p.sum(0)) - p.T @ p)[1:, 1:] + ridge * np.eye(len(b))
        step, t = np.linalg.solve(hess, grad), 1.0
        while value(b + t * step) < value(b) - 1e-9 and t > 1e-6:
            t /= 2
        b = b + t * step
        if np.abs(t * step).max() < 1e-8:
            break
    return np.r_[0.0, b]


def analyze(raw, record, parity, smoke=False):
    """raw: one dict per (model, seed); record: one dict per evaluation question; parity: see check_parity."""
    got = {(z["model"], z["seed"]): z for z in raw}
    seeds = sorted({s for _, s in got})
    missing = [(m, s) for m in ARMS + COMPARATORS for s in (seeds if smoke else SEEDS) if (m, s) not in got]
    if missing:
        return dict(decision="incomplete", missing=missing)
    hops, group = np.array([r["hops"] for r in record]), np.array([r["group"] for r in record])
    gold = [set(r["chain"]) for r in record]
    exact = lambda picks: np.array([set(p) == g for p, g in zip(picks, gold, strict=True)], float)
    hit = {m: np.stack([exact(got[m, s]["picks"]) for s in seeds]) for m in ARMS + COMPARATORS}
    diff = lambda a, b: hit[a] - hit[b]
    name = lambda a, b: f"{a}-{b}"
    masks = [("all", hops > 0)] + [(f"{h}hop", hops == h) for h in SIZES if (hops == h).any()]
    out = dict(smoke=smoke, questions=len(record), groups=int(len(np.unique(group))), parity=parity, exact_set={}, contrasts={})
    for label, m in masks:
        out["exact_set"][label] = {c: float(v[:, m].mean()) for c, v in hit.items()}
        out["contrasts"][label] = {name(a, b): interval(diff(a, b).mean(0)[m], group[m]) for a, b in CONTRASTS + SECONDARY}
    out["per_seed"] = {name(a, b): [float(v) for v in diff(a, b).mean(1)] for a, b in CONTRASTS + SECONDARY}
    out["seeds_and_groups_resampled"] = {name(a, b): interval(diff(a, b).mean(0), group, diff(a, b)) for a, b in CONTRASTS}
    whole = np.array([r["whole_file_group"] for r in record])
    out["groups_over_whole_file"] = {name(a, b): interval(diff(a, b).mean(0), whole) for a, b in CONTRASTS}
    fresh = ~np.array([r["support_seen_in_fitting"] for r in record])
    if fresh.any():
        out["no_support_seen_in_fitting"] = {name(a, b): interval(diff(a, b).mean(0)[fresh], group[fresh]) for a, b in CONTRASTS}

    # size chosen by the model: argmax over all sets of 2 to 4 passages of score(S) + bias of its size
    out["size_chosen"] = {}
    chosen = {}
    for m in ARMS:
        sizes, biases = [], []
        for s in seeds:
            z = got[m, s]
            bias = size_bias(z["fit_logz"], z["fit_k"])
            sizes.append(np.array(SIZES)[np.argmax(np.array(z["best"]) + bias, 1)])
            biases.append(bias.tolist())
        sizes = np.stack(sizes)
        chosen[m] = hit[m] * (sizes == hops)  # the best set of the right size is the pick with k given
        out["size_chosen"][m] = dict(exact_set={label: float(chosen[m][:, q].mean()) for label, q in masks},
                                     right_size=float((sizes == hops).mean()), bias=biases)
    out["size_chosen"]["contrasts"] = {name(a, b): interval((chosen[a] - chosen[b]).mean(0), group)
                                       for a, b in CONTRASTS if b in ARMS}
    out["mean_log_p_gold"] = {m: float(np.mean([got[m, s]["logp_gold"] for s in seeds])) for m in ARMS}

    # the registered tests
    main = out["contrasts"]["all"]
    p = {name(a, b): sign_flip(diff(a, b).mean(0), group, NONINFERIORITY, False) if b == "sel_evidence_iter"
         else sign_flip(diff(a, b).mean(0), group) for a, b in CONTRASTS}
    adjusted = holm(p)
    out["tests"] = dict(p=p, holm=adjusted)
    better = lambda b: bool(main[name("tree", b)]["mean"] >= MIN_GAIN and adjusted[name("tree", b)] < ALPHA)
    h1 = bool(main["tree-sel_evidence_iter"]["ci"][0] > -NONINFERIORITY) if parity["valid"] else None
    marks = dict(H1_noninferior_to_iterative=h1, H2_above_pairsum=better("pairsum"), H2_above_chain=better("chain"),
                 H3_cycle_exclusion_matters=better("nocycle"),
                 kill_tree_minus_unary_below_5=bool(main["tree-unary"]["mean"] < KILL))
    out["marks"] = marks
    if smoke:
        out["decision"] = "smoke: no decision"
    elif marks["kill_tree_minus_unary_below_5"]:
        out["decision"] = "stop"
    elif h1 and marks["H2_above_pairsum"] and marks["H2_above_chain"]:
        out["decision"] = "go on"
    else:
        out["decision"] = "not established: " + ", ".join(k for k in ("H1_noninferior_to_iterative", "H2_above_pairsum", "H2_above_chain") if not marks[k])
    return out


def check_parity(raw, record, exp):
    """The comparators against the rows that exp26 saved with the same encoding, on the 3 and 4 hop questions."""
    folder = Path(exp)
    ids = [i for i, _ in json.loads((folder / "exp25_oracle_bridge/results/allocation.json").read_bytes())]
    old = {z["seed"]: z for z in map(json.loads, (folder / "exp26_answer_control/results/raw.jsonl").read_text().splitlines())}
    place = {r["id"]: i for i, r in enumerate(record)}
    out = {}
    for z in raw:
        if z["model"] in COMPARATORS:
            saved = dict(zip(ids, old[z["seed"]]["e_iter" if z["model"] == "sel_evidence_iter" else "q_only"], strict=True))
            pairs = [(int(set(z["picks"][place[i]]) == set(record[place[i]]["chain"])), v) for i, v in saved.items() if i in place]
            out[f"{z['model']}_s{z['seed']}"] = float(np.mean([a != b for a, b in pairs])) if pairs else None
    return dict(share_of_questions_that_differ=out, valid=bool(out) and all(v is not None and v <= TOLERANCE for v in out.values()))


def analyze_folder(folder):
    folder = Path(folder)
    meta = json.loads((folder / "run.json").read_bytes())
    assert sha(folder / "raw.jsonl") == meta["raw_sha256"], "raw.jsonl is not the one of this run"
    assert sha(folder / "allocation.json") == meta["allocation_sha256"], "allocation.json is not the one of this run"
    raw = [json.loads(line) for line in (folder / "raw.jsonl").read_text().splitlines()]
    results = analyze(raw, json.loads((folder / "allocation.json").read_bytes()), json.loads((folder / "parity.json").read_bytes()),
                      meta["smoke"])
    (folder / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    return results


# ---------------------------------------------------------------- run

def provision():
    """The pinned repository, the models and the pinned training file: (experiments, a1, models, train file, model hashes)."""
    work = Path("/tmp/exp36_" + PIN[:7])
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


def comparators(rows, seeds, a1, models, hashes, tok, passes):
    """Picks of the exp19 selectors with k given, using exp25's retrieval and exp26's encoding."""
    import torch
    from data import chain, paragraphs_of
    from safetensors.torch import load_file
    from transformers import AutoModelForSequenceClassification

    import exp25_kaggle as x
    from exp26_kaggle import batches

    rows = [dict(q=r["question"], p=paragraphs_of(r)[1], chain=chain(r)) for r in rows]
    tokens = {p: len(tok(p, add_special_tokens=False)["input_ids"]) for r in rows for p in r["p"]}
    model = AutoModelForSequenceClassification.from_pretrained(str(a1)).eval().to(DEV)

    def scorer(tag):
        f = models / tag / "model" / "model.safetensors"
        assert sha(f) == hashes[tag], f
        missing, unexpected = model.load_state_dict({k: v.float() for k, v in load_file(str(f)).items()}, strict=False)
        assert not unexpected and all("position_ids" in k for k in missing)

        @torch.inference_mode()
        def score(pairs):
            out = np.full(len(pairs), np.nan)
            for mode, idx in batches([len(q) + len(p) for q, p in pairs], [tokens[p] for _, p in pairs], 128):
                enc = tok([pairs[i][0] for i in idx], [pairs[i][1] for i in idx], truncation=mode, max_length=MAX_LENGTH,
                          padding=True, return_tensors="pt")
                out[idx] = model(**enc.to(DEV)).logits.float().view(-1).cpu().numpy()
            assert np.isfinite(out).all()
            passes["comparators"] += len(pairs)
            return out

        return score

    for s in seeds:
        t0 = time.time()
        picks = x.greedy(scorer(f"evidence_s{s}"), rows, lambda r, t, p: [r["p"][j] for j in p])
        yield dict(model="sel_evidence_iter", seed=s, seconds=round(time.time() - t0, 1), picks=picks)
        t0 = time.time()
        picks = x.one_pass(scorer(f"question_only_s{s}"), rows)
        yield dict(model="sel_question_1shot", seed=s, seconds=round(time.time() - t0, 1), picks=picks)


def fit_arm(arm, seed, a1, fit_data, eval_data, out, a, passes):
    from safetensors.torch import save_file

    t0 = time.time()
    model = build_model(a1, arm, seed)
    curve = train(model, fit_data, seed, a)
    passes["training"] += a.epochs * sum(len(q["pairs"]) for q in fit_data)
    t1 = time.time()
    z, z_fit = predict(model, eval_data, a.amp), predict(model, fit_data, a.amp)
    passes["evaluation"] += sum(len(q["pairs"]) for q in eval_data + fit_data)
    t2 = time.time()
    np.savez_compressed(out / f"potentials_{arm}_s{seed}.npz", root=np.stack([r for r, _ in z]), edge=np.stack([e for _, e in z]))
    (out / "models").mkdir(exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(out / "models" / f"{arm}_s{seed}.safetensors"))
    best = [decode(arm, *p, q["gold"]) for p, q in zip(z, eval_data)]
    fit = [decode(arm, *p, q["gold"]) for p, q in zip(z_fit, fit_data)]
    short = lambda v: [round(float(u), 5) for u in v]
    return dict(model=arm, seed=seed, train_seconds=round(t1 - t0, 1), encode_seconds=round(t2 - t1, 1),
                decode_seconds=round(time.time() - t2, 1),
                picks=[b["sets"][SIZES.index(len(q["gold"]))] for b, q in zip(best, eval_data)],
                sets=[b["sets"] for b in best], best=[short(b["best"]) for b in best], logz=[short(b["logz"]) for b in best],
                logp_gold=short(b["logp_gold"] for b in best), fit_logz=[short(b["logz"]) for b in fit],
                fit_k=[len(q["gold"]) for q in fit_data], loss=curve)


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze", metavar="DIR")
    ap.add_argument("--smoke", action="store_true", default=SMOKE)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--step-questions", type=int, default=1, help="questions per optimiser step")
    ap.add_argument("--micro-questions", type=int, default=1, help="questions per backward pass")
    ap.add_argument("--amp", action="store_true", help="16-bit encoder for the trained arms (the comparators stay in 32)")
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
    seeds = SEEDS
    print("fitted", len(fit), dict(Counter(len(r["question_decomposition"]) for r in fit)), "evaluation", len(rows),
          dict(Counter(r["hops"] for r in record)), "groups", len({r["group"] for r in record}),
          "support seen in fitting", sum(r["support_seen_in_fitting"] for r in record), flush=True)
    if a.smoke:  # spread over the hop counts, which the ids sort
        fit, seeds = fit[:: max(1, len(fit) // 24)], SEEDS[:1]
        every = slice(None, None, max(1, len(rows) // 48))
        rows, record = rows[every], record[every]
    (out / "allocation.json").write_text(json.dumps(record) + "\n")
    tok = AutoTokenizer.from_pretrained(str(a1))
    fit_data, eval_data = tokenize(tok, fit), tokenize(tok, rows)
    passes, raw = Counter(), []
    with (out / "raw.jsonl").open("w") as fh:
        def keep(z):
            raw.append(z)
            fh.write(json.dumps(z) + "\n")
            fh.flush()
            print("done", z["model"], "seed", z["seed"], round(time.time() - started), "s", flush=True)

        for z in comparators(rows, seeds, a1, models, hashes, tok, passes):
            keep(z)
        parity = check_parity(raw, record, exp)
        (out / "parity.json").write_text(json.dumps(parity, indent=1) + "\n")
        print("parity with exp26", parity, flush=True)
        for s in seeds:
            for arm in ARMS:
                keep(fit_arm(arm, s, a1, fit_data, eval_data, out, a, passes))
    script = Path(__file__) if "__file__" in globals() else None
    meta = dict(pin=PIN, smoke=a.smoke, args={k: v for k, v in vars(a).items() if k != "analyze"}, seeds=list(seeds),
                versions=[sys.version.split()[0], torch.__version__, transformers.__version__, np.__version__],
                gpu=torch.cuda.get_device_name(0) if DEV == "cuda" else "none", start=started, end=time.time(),
                passes=dict(passes, total=sum(passes.values())), fitted_questions=len(fit),
                raw_sha256=sha(out / "raw.jsonl"), allocation_sha256=sha(out / "allocation.json"),
                script_sha256=sha(script) if script and script.exists() else None)
    if DEV == "cuda":
        meta["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    (out / "run.json").write_text(json.dumps(meta, indent=1) + "\n")
    results = analyze_folder(out)
    print(json.dumps(results, indent=1))
    print("DECISION", results["decision"])
    return results


if __name__ == "__main__":
    main()
