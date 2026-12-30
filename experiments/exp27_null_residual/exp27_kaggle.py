"""Experiment 27: screening of a residual evidence correction that is trained to be zero under wrong evidence.

One Kaggle script. Fetches the repository at a pinned commit (exp12 data code, exp25 selection and bootstrap code and
allocation), the pinned MuSiQue training file, and starts from the Sel-Question and Sel-Evidence selectors of exp19.
Rules in PROTOCOL.md. Outputs in /kaggle/working/exp27_<pin>.
"""
import copy
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

PIN = "e7413fff0f7381bd055588d0f1eb5d3c973171e0"
SMOKE = False  # the smoke kernel sets this to True: tiny sizes, one seed, no result
SEEDS = (0,) if SMOKE else (0, 1, 2)
ARMS = ("residual", "residual_nopenalty", "concat", "concat_wrong")
SYSTEMS = (*ARMS, "rule", "q_only", "e_iter")
N_TRAIN, N_TUNE_LONG, N_TUNE_SHORT = (24, 3, 3) if SMOKE else (2000, 100, 100)
BETAS = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)
MARGIN, LAMBDA, BATCH, LR, N_NEG = 0.03, 1.0, 16, 2e-5, 6


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(*args):
    subprocess.run(args, check=True)


# ---------------------------------------------------------------- questions and examples

def split(x, everything, exp):
    """Evaluation (the exp25 questions), training and rule-tuning questions, with no subquestion shared with evaluation."""
    load = lambda name: json.loads((exp / name).read_bytes())
    by = {r["id"]: r for r in everything}
    allocation = load("exp25_oracle_bridge/results/allocation.json")
    evaluation = [by[i] for i, _ in allocation]
    used = {i for i, _ in allocation} | {i for i, _ in load("exp19_evidence_controls/allocation.json")["test"]}
    for f in exp.glob("exp*/split_ids.json"):
        used |= {i for v in json.loads(f.read_bytes()).values() for i in v}
    used |= {r[0] for r in load("exp18_semantic_conditioning/manifest.json")["rows"]}
    pool = load("exp12_matched_control/split_ids.json")["train"]
    used |= {pool[i] for i in np.random.default_rng(9).permutation(len(pool))[:1000]}  # fitted in exp19
    used |= {s[0] for s in load("exp20_role_contrast/natural.json")}
    used |= {i for i, _ in load("exp21_benefit_by_rank/allocation.json")["test"]}
    atoms = {z["id"] for r in evaluation for z in r["question_decomposition"]}
    free = sorted(
        (r for r in everything
         if r["id"] not in used and len(r["paragraphs"]) == 20
         and len({z["paragraph_support_idx"] for z in r["question_decomposition"]}) == len(r["question_decomposition"])
         and not {z["id"] for z in r["question_decomposition"]} & atoms),
        key=lambda r: hashlib.sha256(("exp27:" + r["id"]).encode()).hexdigest(),
    )
    atoms_of = lambda r: {z["id"] for z in r["question_decomposition"]}
    long = [r for r in free if len(r["question_decomposition"]) > 2]
    short = [r for r in free if len(r["question_decomposition"]) == 2]
    tune = long[:N_TUNE_LONG] + short[:N_TUNE_SHORT]
    taken = set().union(*map(atoms_of, tune))  # training shares no subquestion with tuning
    long = [r for r in long[N_TUNE_LONG:] if not atoms_of(r) & taken]
    short = [r for r in short[N_TUNE_SHORT:] if not atoms_of(r) & taken]
    train = long[: N_TRAIN // 2 if SMOKE else N_TRAIN]
    train += short[: N_TRAIN - len(train)]
    return evaluation, [g for _, g in allocation], train, tune


def examples(rows, seed=27):
    """Training items (kind, question, earlier passages, candidate, label) for the steps after the first. Each
    candidate appears with the right and with a wrong prefix, with the same label. Half of the wrong prefixes are
    passages of the same question, half of another; no candidate is one of the passages of either prefix."""
    out = []
    order = np.random.default_rng(seed).permutation(len(rows))
    for qi, r in enumerate(rows):
        paras, ch = r["p"], r["chain"]
        non = [i for i in range(len(paras)) if i not in ch]
        for t in range(1, len(ch)):
            rng = np.random.default_rng([seed, qi, t])
            right = [paras[i] for i in ch[:t]]
            donors = (rows[j] for j in np.roll(order, -(qi * 4 + t)) if j != qi and len(rows[j]["chain"]) > t)
            donor = next(donors, None) if (qi + t) % 2 == 0 else None
            if donor is None:
                bad = [int(i) for i in rng.choice(non, t, replace=False)]
                wrong = [paras[i] for i in bad]
            else:
                bad, wrong = [], [donor["p"][i] for i in donor["chain"][:t]]
            left = [i for i in non if i not in bad]
            cands = [(i, 1.0) for i in ch[t:]] + [(int(i), 0.0) for i in rng.choice(left, N_NEG, replace=False)]
            out += [("right", r["q"], right, paras[i], y) for i, y in cands]
            out += [("wrong", r["q"], wrong, paras[i], y) for i, y in cands]
    return out


def join(q, context):
    return " [SEP] ".join([q, *reversed(context)])


# ---------------------------------------------------------------- selection

def greedy(rows, score):
    """k greedy steps. score(row_indices, step, contexts, pools) returns one array per row."""
    picked = [[] for _ in rows]
    for t in range(max(len(r["chain"]) for r in rows)):
        live = [i for i, r in enumerate(rows) if t < len(r["chain"])]
        pools = [[j for j in range(len(rows[i]["p"])) if j not in picked[i]] for i in live]
        scores = score(live, t, [[rows[i]["p"][j] for j in picked[i]] for i in live], pools)
        for i, s, pool in zip(live, scores, pools):
            picked[i].append(min(zip(pool, s), key=lambda z: (-z[1], z[0]))[0])
    return [int(set(p) == set(r["chain"])) for r, p in zip(rows, picked)]


def one_step(rows, score, wrong, strict=False):
    """At every later step, with the right or a wrong prefix on the same candidates: is the top candidate one of the
    supports still to be found (strict=True: the next one in the annotated order)?"""
    steps = [(i, t) for i, r in enumerate(rows) for t in range(1, len(r["chain"]))]
    contexts, pools = [], []
    for i, t in steps:
        ch, n = rows[i]["chain"], len(rows[i]["p"])
        non = [j for j in range(n) if j not in ch]
        bad = [int(j) for j in np.random.default_rng([99, i, t]).choice(non, t, replace=False)]
        contexts.append([rows[i]["p"][j] for j in (bad if wrong else ch[:t])])
        pools.append([j for j in range(n) if j not in ch[:t] and j not in bad])
    scores = []
    for t in sorted({t for _, t in steps}):
        here = [k for k, (_, u) in enumerate(steps) if u == t]
        got = score([steps[k][0] for k in here], t, [contexts[k] for k in here], [pools[k] for k in here])
        scores += list(zip(here, got))
    hits = [[] for _ in rows]
    for k, s in sorted(scores, key=lambda z: z[0]):
        i, t = steps[k]
        want = rows[i]["chain"][t : t + 1] if strict else rows[i]["chain"][t:]
        hits[i].append(int(min(zip(pools[k], s), key=lambda z: (-z[1], z[0]))[0] in want))
    return [float(np.mean(h)) for h in hits]


def mentioned(row, j, context):
    title = row["titles"][j].lower()
    return float(any(title in c.lower() for c in context))


# ---------------------------------------------------------------- analysis

def decide(c):
    """c[measure][contrast] has mean and ci; measures 'exact' and 'wrong'."""
    E, W = c["exact"], c["wrong"]
    gain = lambda x: x["mean"] >= MARGIN and x["ci"][0] > 0
    uses = gain(E["residual-rule"]) and gain(E["residual-q_only"])
    not_worse = all(E[f"residual-{b}"]["ci"][0] > -MARGIN for b in ("concat", "concat_wrong"))
    beats = lambda m: all(gain(m[f"residual-{b}"]) for b in ("concat", "concat_wrong"))
    better = beats(E) or (beats(W) and gain(W["residual-residual_nopenalty"]))
    if uses and not_worse and better:
        return "positive"
    short = any(E[k]["mean"] < MARGIN for k in ("residual-rule", "residual-q_only"))
    worse = any(E[f"residual-{b}"]["ci"][1] < -MARGIN for b in ("concat", "concat_wrong"))
    short_of = lambda m: any(m[f"residual-{b}"]["mean"] < MARGIN for b in ("concat", "concat_wrong"))
    nowhere = short_of(E) and (short_of(W) or W["residual-residual_nopenalty"]["mean"] < MARGIN)
    return "negative" if short or worse or nowhere else "inconclusive"


def analyze(x, raw, group, hops):
    """raw[seed][measure][system] holds one value per evaluation question."""
    group, hops = np.asarray(group), np.asarray(hops)
    out = dict(mean={}, contrasts={}, per_seed={})
    others = [s for s in SYSTEMS if s != "residual"]
    for m in ("exact", "right", "wrong", "right_strict", "wrong_strict"):
        v = {s: np.array([raw[k][m][s] for k in sorted(raw)], float) for s in SYSTEMS}
        out["mean"][m] = {name: {s: float(v[s].mean(0)[mask].mean()) for s in SYSTEMS}
                          for name, mask in (("all", hops > 0), ("3hop", hops == 3), ("4hop", hops == 4)) if mask.any()}
        out["contrasts"][m] = {f"residual-{b}": x.interval((v["residual"] - v[b]).mean(0), group) for b in others}
        out["per_seed"][m] = {f"residual-{b}": [float(a) for a in (v["residual"] - v[b]).mean(1)] for b in others}
    out["decision"] = decide(out["contrasts"])
    return out


# ---------------------------------------------------------------- run

def main():
    run(sys.executable, "-m", "pip", "install", "-q", "transformers==5.24.1")  # as in exp19
    import torch
    import transformers
    from safetensors.torch import load_file
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    started = time.time()
    device = "cuda"
    assert torch.cuda.is_available(), "turn the GPU on"
    work = Path("/tmp/exp27_" + PIN[:7])
    work.mkdir(exist_ok=True)
    if not (work / ".git").exists():
        run("git", "-C", str(work), "init", "-q")
    run("git", "-C", str(work), "fetch", "-q", "--depth=1", "https://github.com/arnml/qualiusp2026.git", PIN)
    run("git", "-C", str(work), "checkout", "-q", "FETCH_HEAD")
    exp = work / "experiments"
    found = list(Path("/kaggle/input").rglob("a1/model.safetensors"))
    assert len(found) == 1, found
    a1 = found[0].parent
    out = Path("/kaggle/working") / ("exp27_" + PIN[:7])
    out.mkdir(exist_ok=True, parents=True)
    sys.path[:0] = [str(exp / "exp25_oracle_bridge"), str(exp / "exp12_matched_control")]
    import exp25_kaggle as x
    from data import chain, paragraphs_of

    train_file = Path("/tmp") / x.TRAIN_NAME
    if not train_file.exists() or sha(train_file) != x.TRAIN_SHA:
        run("curl", "-fsSL", "--retry", "3", "-o", str(train_file), x.TRAIN_URL)
    assert sha(train_file) == x.TRAIN_SHA and sha(a1 / "model.safetensors") == x.A1_SHA
    with train_file.open(encoding="utf8") as fh:
        everything = [json.loads(line) for line in fh]
    evaluation, group, train, tune = split(x, everything, exp)
    if SMOKE:
        evaluation, group = evaluation[::100], group[::100]

    def row(r):
        titles, paras = paragraphs_of(r)
        return dict(q=r["question"], p=paras, titles=titles, chain=chain(r))

    hops = [len(r["question_decomposition"]) for r in evaluation]
    allocation = dict(train=[r["id"] for r in train], tune=[r["id"] for r in tune])
    (out / "allocation.json").write_text(json.dumps(allocation) + "\n")
    print("evaluation", len(evaluation), "train", len(train), dict(Counter(len(r["question_decomposition"]) for r in train)), "tune", len(tune), flush=True)
    evaluation, train, tune = [row(r) for r in evaluation], [row(r) for r in train], [row(r) for r in tune]
    assert len(train) == N_TRAIN and len(tune) == N_TUNE_LONG + N_TUNE_SHORT

    tok = AutoTokenizer.from_pretrained(str(a1))
    tokens = {}
    hashes = json.loads((exp / "exp19_evidence_controls/results/run.json").read_bytes())["hashes"]

    def selector(tag):
        model = AutoModelForSequenceClassification.from_pretrained(str(a1))
        f = a1.parent / "models" / tag / "model" / "model.safetensors"
        assert sha(f) == hashes[tag], f
        missing, unexpected = model.load_state_dict({k: v.float() for k, v in load_file(str(f)).items()}, strict=False)
        assert not unexpected and all("position_ids" in k for k in missing)
        return model.to(device)

    def encode_pairs(pairs):
        """Truncation chosen pair by pair, as in exp26, keeping at least a few tokens of the query."""
        rows_ = []
        for q, p in pairs:
            if p not in tokens:
                tokens[p] = len(tok(p, add_special_tokens=False)["input_ids"])
            mode = "longest_first" if tokens[p] > 500 else "only_first"
            rows_.append(tok(q, p, truncation=mode, max_length=512))
        return tok.pad(rows_, return_tensors="pt").to(device)

    @torch.inference_mode()
    def logits(model, pairs, batch=128):
        """Scores are kept on the model: each pair is computed once after fitting."""
        model.eval()
        cache = model.__dict__.setdefault("seen_pairs", {})
        new = sorted({p for p in pairs if p not in cache}, key=lambda p: (len(p[0]) + len(p[1]), p))
        for s in range(0, len(new), batch):
            part = new[s : s + batch]
            z = model(**encode_pairs(part)).logits.float().view(-1).cpu().numpy()
            assert np.isfinite(z).all()
            cache.update(zip(part, z.tolist()))
        return np.array([cache[p] for p in pairs])

    def grouped(flat, pools):
        k, out_ = 0, []
        for pool in pools:
            out_.append(np.asarray(flat[k : k + len(pool)]))
            k += len(pool)
        return out_

    def fit(model, ex, seed, arm, base):
        """One epoch, exp12 optimiser. Every arm gets the same batches in the same order; only the loss differs:
        which items count and whether the frozen score is added."""
        torch.manual_seed(seed)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
        total = math.ceil(len(ex) / BATCH)
        warm = max(1, int(0.1 * total))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (total - s) / max(1, total - warm)))
        order = list(range(len(ex)))
        random.Random(seed).shuffle(order)
        model.train()
        for step in range(total):
            part = [ex[i] for i in order[step * BATCH : (step + 1) * BATCH]]
            z = model(**encode_pairs([(join(q, c), p) for _, q, c, p, _ in part])).logits.squeeze(-1)
            y = torch.tensor([e[4] for e in part], device=device)
            wrong = torch.tensor([e[0] == "wrong" for e in part], device=device)
            b = torch.tensor([base[e[1], e[3]] for e in part], device=device, dtype=z.dtype)
            added = b + z if arm.startswith("residual") else z
            each = torch.nn.functional.binary_cross_entropy_with_logits(added, y, reduction="none")
            if arm == "residual":
                each = torch.where(wrong, LAMBDA * z**2, each)
            elif arm in ("residual_nopenalty", "concat"):
                each = torch.where(wrong, torch.zeros_like(each), each)
            loss = each.mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 500 == 0:
                print(f"  step {step}/{total} loss {loss.item():.4f} {round(time.time() - started)} s", flush=True)
        return model.eval()

    ex = examples(train)
    print("examples", dict(Counter(e[0] for e in ex)), flush=True)
    raw = {}
    for s in SEEDS:
        q_model = selector(f"question_only_s{s}")

        def base_scores(rows):
            flat = logits(q_model, [(r["q"], p) for r in rows for p in r["p"]])
            return grouped(flat, [r["p"] for r in rows])

        train_base = {(r["q"], p): float(v) for r, z in zip(train, base_scores(train)) for p, v in zip(r["p"], z)}

        def concat_score(model, rows, base):
            def score(idx, t, contexts, pools):
                if t == 0:
                    return [base[i][pool] for i, pool in zip(idx, pools)]
                pairs = [(join(rows[i]["q"], c), rows[i]["p"][j]) for i, c, pool in zip(idx, contexts, pools) for j in pool]
                return grouped(logits(model, pairs), pools)
            return score

        def added_score(rows, base, delta=None, beta=None):
            """Frozen selector plus, after the first step, a learned correction or the name-mention rule."""
            def score(idx, t, contexts, pools):
                got = [base[i][pool] for i, pool in zip(idx, pools)]
                if t == 0:
                    return got
                if delta is None:
                    return [g + beta * np.array([mentioned(rows[i], j, c) for j in pool]) for g, i, c, pool in zip(got, idx, contexts, pools)]
                pairs = [(join(rows[i]["q"], c), rows[i]["p"][j]) for i, c, pool in zip(idx, contexts, pools) for j in pool]
                return [g + d for g, d in zip(got, grouped(logits(delta, pairs), pools))]
            return score

        tune_base = base_scores(tune)
        tuned = {b: float(np.mean(greedy(tune, added_score(tune, tune_base, beta=b)))) for b in BETAS}
        beta = max(BETAS, key=tuned.get)  # ties: the smaller beta
        eval_base = base_scores(evaluation)
        scorers = dict(rule=added_score(evaluation, eval_base, beta=beta),
                       q_only=lambda idx, t, c, pools: [eval_base[i][pool] for i, pool in zip(idx, pools)],
                       e_iter=concat_score(selector(f"evidence_s{s}"), evaluation, eval_base))
        # does the frozen selector leave anything to correct on the training items?
        right = [e for e in ex if e[0] == "right"]
        err = np.array([abs(1 / (1 + math.exp(-train_base[e[1], e[3]])) - e[4]) for e in right])
        print("seed", s, "frozen error on right-prefix training items: mean", round(float(err.mean()), 3),
              "share above 0.1", round(float((err > 0.1).mean()), 3), flush=True)
        for arm in ARMS:
            print("seed", s, "fitting", arm, flush=True)
            torch.manual_seed(s)
            model = copy.deepcopy(q_model)
            if arm.startswith("residual"):
                torch.nn.init.zeros_(model.classifier.weight)
                torch.nn.init.zeros_(model.classifier.bias)
            fit(model, ex, s, arm, train_base)
            if arm.startswith("residual"):
                scorers[arm] = added_score(evaluation, eval_base, delta=model)
                if arm == "residual" and not SMOKE:
                    model.save_pretrained(out / f"residual_s{s}")
            else:
                scorers[arm] = concat_score(model, evaluation, eval_base)
        raw[s] = dict(exact={}, right={}, wrong={}, right_strict={}, wrong_strict={}, beta=beta, tuned=tuned,
                      frozen_error=float(err.mean()))
        for name in SYSTEMS:
            raw[s]["exact"][name] = greedy(evaluation, scorers[name])
            raw[s]["right"][name] = one_step(evaluation, scorers[name], wrong=False)
            raw[s]["wrong"][name] = one_step(evaluation, scorers[name], wrong=True)
            raw[s]["right_strict"][name] = one_step(evaluation, scorers[name], wrong=False, strict=True)
            raw[s]["wrong_strict"][name] = one_step(evaluation, scorers[name], wrong=True, strict=True)
            print("seed", s, name, "exact", round(float(np.mean(raw[s]["exact"][name])), 4),
                  "right", round(float(np.mean(raw[s]["right"][name])), 4),
                  "wrong", round(float(np.mean(raw[s]["wrong"][name])), 4), round(time.time() - started), "s", flush=True)
        (out / f"raw_s{s}.json").write_text(json.dumps(raw[s]) + "\n")

    if SMOKE:
        print("SMOKE ran through", round(time.time() - started), "s")
        return
    results = analyze(x, raw, group, hops)
    results["beta"] = {s: raw[s]["beta"] for s in raw}
    (out / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    meta = dict(pin=PIN, versions=[sys.version.split()[0], torch.__version__, transformers.__version__, np.__version__],
                start=started, end=time.time(), raw={f"raw_s{s}.json": sha(out / f"raw_s{s}.json") for s in SEEDS})
    (out / "run.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(results, indent=1))
    print("DECISION", results["decision"])


if __name__ == "__main__":
    main()
