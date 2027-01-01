"""Experiment 32 (kill test): can a selector that is not told the number of hops choose a smaller or better set
than a calibrated fixed size? No training of the selector.

Kaggle (one T4):  run as is. It scores, then analyses.
CPU only:         python exp32_kaggle.py analyze <folder with scores.npz>

It reuses, at a pinned commit, exp25's question selection and exp26's pair-by-pair truncation, and scores the
Sel-Evidence selectors of exp19 (seeds 0 to 2) from the dataset arnmoya/exp21-selector-models.
The rules are in PROTOCOL.md. Outputs, in /kaggle/working/exp32: scores.npz, results.json, run.json.
"""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PIN = "a5163ca9bd7b8d4aac4cfae04044a0a618f3ad54"
SEEDS = (0, 1, 2)
STEPS = 6  # greedy steps scored; deeper positions are ordered by the last step's scores
CANDIDATES = 20
TWO_HOP = 1156  # two-hop questions added, by whole linked groups
LEVELS = (0.8, 0.9)
DRAWS, BOOT_SEED = 10000, 32
RULES = ("fixed", "threshold", "logistic")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(*args):
    subprocess.run(args, check=True)


# ---------------------------------------------------------------- questions

def two_hop(everything, exp, taken, linked_groups):
    """Two-hop training questions under exp25's exclusions, by whole linked groups, in a fixed hashed order."""
    load = lambda name: json.loads((exp / name).read_bytes())
    pool = load("exp12_matched_control/split_ids.json")["train"]
    fit = [pool[i] for i in np.random.default_rng(9).permutation(len(pool))[:1000]]
    by = {r["id"]: r for r in everything}
    fitted = {z["id"] for i in fit for z in by[i]["question_decomposition"]}
    read = {i for v in load("exp13_cascade/split_ids.json").values() for i in v}
    read |= {i for i, _ in load("exp19_evidence_controls/allocation.json")["test"]}
    ok = []
    for r in everything:
        d = r["question_decomposition"]
        if len(d) != 2 or r["id"] in read or {z["id"] for z in d} & fitted:
            continue
        if len({z["paragraph_support_idx"] for z in d}) != 2 or len(r["paragraphs"]) != CANDIDATES:
            continue
        ok.append(r)
    both = taken + ok
    members = {}
    for r, g in zip(both, linked_groups(both)):
        members.setdefault(g, []).append(r)
    chosen = []
    key = lambda g: hashlib.sha256(("exp32:" + min(r["id"] for r in members[g])).encode()).hexdigest()
    for g in sorted(members, key=key):
        if len(chosen) >= TWO_HOP:
            break
        chosen += [r for r in members[g] if len(r["question_decomposition"]) == 2]
    return sorted(chosen, key=lambda r: r["id"])


# ---------------------------------------------------------------- greedy trajectory

def trajectory(score, rows):
    """STEPS greedy steps that ignore the true number of hops. Returns the scores of every step (NaN = already picked)."""
    out = np.full((len(rows), STEPS, CANDIDATES), np.nan, dtype=np.float32)
    picked = [[] for _ in rows]
    for t in range(STEPS):
        pools = [[j for j in range(CANDIDATES) if j not in p] for p in picked]
        pairs = [(" [SEP] ".join([r["q"], *[r["p"][j] for j in reversed(p)]]), r["p"][c])
                 for r, p, pool in zip(rows, picked, pools) for c in pool]
        z, k = score(pairs), 0
        for i, pool in enumerate(pools):
            s = z[k : k + len(pool)]
            k += len(pool)
            out[i, t, pool] = s
            picked[i].append(pool[int(np.argmax(s))])
    return out


def sequence(steps):
    """Full order of the 20 candidates and the score each position was chosen with."""
    n = len(steps)
    order = np.zeros((n, CANDIDATES), int)
    value = np.zeros((n, CANDIDATES))
    for i in range(n):
        done = []
        for t in range(STEPS):
            j = int(np.nanargmax(steps[i, t]))
            done.append(j)
            value[i, t] = steps[i, t, j]
        last = steps[i, STEPS - 1]
        rest = sorted((j for j in range(CANDIDATES) if j not in done), key=lambda j: (-last[j], j))
        order[i] = done + rest
        value[i, STEPS:] = last[rest]
    return order, value


# ---------------------------------------------------------------- stopping rules: each returns sizes for one parameter

def sizes_fixed(value, k, u=None):
    """K for every question. A fractional K mixes floor(K) and floor(K)+1 by a fixed per-question number, so that
    the fixed rule can hit a coverage target as tightly as the adaptive ones."""
    whole = int(np.floor(k))
    extra = 0 if u is None else (u < k - whole).astype(int)
    return np.minimum(np.full(len(value), whole) + extra, CANDIDATES)


def sizes_threshold(value, tau):
    """Leading picks whose score reaches tau, at least one."""
    below = value < tau
    first = np.where(below.any(1), below.argmax(1), CANDIDATES)
    return np.maximum(first, 1)


def features(value):
    """One row per question and prefix size 1..19: last score taken, next score, their gap, size, size squared."""
    t = np.arange(1, CANDIDATES)
    last, nxt = value[:, :-1], value[:, 1:]
    size = np.broadcast_to(t, last.shape)
    return np.stack([np.ones_like(last), last, nxt, last - nxt, size / 10, (size / 10) ** 2], -1)


def fit_logistic(x, y, ridge=1e-3, steps=50):
    w = np.zeros(x.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
        g = x.T @ (p - y) + ridge * w
        h = (x * (p * (1 - p))[:, None]).T @ x + ridge * np.eye(len(w))
        step = np.linalg.solve(h, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def sizes_logistic(prob, rho):
    """First prefix whose estimated probability of being complete exceeds rho; 20 if none."""
    over = prob > rho
    return np.where(over.any(1), over.argmax(1) + 1, CANDIDATES)


# ---------------------------------------------------------------- calibration and evaluation

def outcomes(sizes, need, k):
    """need: smallest prefix holding every support; k: true hops."""
    covered = sizes >= need
    return covered, sizes, covered & (sizes == k)


def calibrate(grid, sizes_of, need, k, level=None):
    """level None: the parameter with the best exact set. Otherwise: smallest mean size whose coverage reaches the
    finite-sample conformal target ceil((n+1) level)/n. grid must go from smaller to larger sets."""
    n = len(need)
    best_value, best = None, grid[-1]
    target = min(1.0, np.ceil((n + 1) * level) / n) if level else None
    for g in grid:
        covered, size, exact = outcomes(sizes_of(g), need, k)
        if level is None:
            if best_value is None or exact.mean() > best_value:
                best_value, best = exact.mean(), g
        elif covered.mean() >= target:
            return g
    return best


def cross_fit(order, value, chain_sets, group_fold):
    """Two folds of whole linked groups: calibrate on one, evaluate on the other. Returns per-question outcomes."""
    n = len(order)
    k = np.array([len(c) for c in chain_sets])
    need = np.array([max(int(np.where(order[i] == j)[0][0]) for j in c) + 1 for i, c in enumerate(chain_sets)])
    modes = ("exact",) + tuple(f"cover{int(100 * a)}" for a in LEVELS)
    out = {(r, m): np.zeros((3, n)) for r in RULES for m in modes}
    x = features(value)
    y = (np.arange(1, CANDIDATES)[None, :] >= need[:, None]).astype(float)
    u = np.random.default_rng(BOOT_SEED).random(n)  # only for the fractional fixed K
    for fold in (0, 1):
        cal, test = group_fold != fold, group_fold == fold
        w = fit_logistic(x[cal].reshape(-1, x.shape[-1]), y[cal].ravel())
        prob = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
        qs = np.unique(np.quantile(value[cal], np.linspace(0, 1, 400)))
        rules = dict(
            fixed=(list(np.arange(1, CANDIDATES + 0.01, 0.05)), lambda g, m: sizes_fixed(value[m], g, u[m])),
            threshold=(list(qs[::-1]) + [-np.inf], lambda g, m: sizes_threshold(value[m], g)),
            logistic=(list(np.unique(np.quantile(prob[cal], np.linspace(0, 1, 400)))) + [1.0],
                      lambda g, m: sizes_logistic(prob[m], g)),
        )
        for name, (grid, sizes) in rules.items():
            for mode in modes:
                level = None if mode == "exact" else int(mode[5:]) / 100
                # a single whole K when the goal is the exact set
                choices = list(range(1, CANDIDATES + 1)) if name == "fixed" and level is None else grid
                g = calibrate(choices, lambda g: sizes(g, cal), need[cal], k[cal], level)
                for row, values in enumerate(outcomes(sizes(g, test), need[test], k[test])):
                    out[name, mode][row, test] = values
    gold = np.stack(outcomes(k, need, k)).astype(float)
    return out, gold


def interval(d, group):
    u, g = np.unique(group, return_inverse=True)
    draws = np.random.default_rng(BOOT_SEED).integers(0, len(u), (DRAWS, len(u)))
    b = np.bincount(g, d, len(u))[draws].sum(1) / np.bincount(g, minlength=len(u))[draws].sum(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(mean=float(d.mean()), ci=[float(lo), float(hi)])


def analyze(steps, chain_sets, group):
    """steps[seed]: (questions, STEPS, CANDIDATES) scores."""
    group = np.asarray(group)
    hops = np.array([len(c) for c in chain_sets])
    # folds: whole groups, in a fixed hashed order, balanced by number of questions
    ids, inverse, count = np.unique(group, return_inverse=True, return_counts=True)
    ranking = sorted(range(len(ids)), key=lambda i: hashlib.sha256(f"exp32-fold:{ids[i]}".encode()).hexdigest())
    fold_of, load = np.zeros(len(ids), int), [0, 0]
    for i in ranking:
        f = int(load[1] < load[0])
        fold_of[i] = f
        load[f] += count[i]
    fold = fold_of[inverse]
    runs = [cross_fit(*sequence(steps[s]), chain_sets, fold) for s in sorted(steps)]
    mean = {key: np.mean([r[0][key] for r in runs], 0) for key in runs[0][0]}
    gold = np.mean([r[1] for r in runs], 0)
    groups_of = dict(all=hops > 0, **{f"{h}hop": hops == h for h in sorted(set(hops.tolist()))})
    res = dict(questions={k: int(m.sum()) for k, m in groups_of.items()}, linked_groups=int(len(ids)),
               gold_k_exact={n: float(gold[2][m].mean()) for n, m in groups_of.items()}, rules={})
    for (rule, mode), v in mean.items():
        res["rules"].setdefault(mode, {})[rule] = {
            n: dict(coverage=float(v[0][m].mean()), size=float(v[1][m].mean()), exact=float(v[2][m].mean()))
            for n, m in groups_of.items()}
    # K1: at 90% coverage, mean size of the best adaptive rule against calibrated fixed K
    adaptive = [r for r in RULES if r != "fixed"]
    best_size = min(adaptive, key=lambda r: mean[r, "cover90"][1].mean())
    fixed = mean["fixed", "cover90"]
    ratio = float(mean[best_size, "cover90"][1].mean() / fixed[1].mean())
    res["k1"] = dict(rule=best_size, size_ratio=ratio,
                     size_minus_fixed=interval(mean[best_size, "cover90"][1] - fixed[1], group),
                     coverage_minus_fixed=interval(mean[best_size, "cover90"][0] - fixed[0], group),
                     keeps_guarantee_claim=bool(ratio <= 0.85))
    # K2: exact set lost when the number of hops is not given
    best_exact = max(RULES, key=lambda r: mean[r, "exact"][2].mean())
    loss = interval(gold[2] - mean[best_exact, "exact"][2], group)
    res["k2"] = dict(rule=best_exact, loss=loss, keeps_audit_claim=bool(loss["mean"] >= 0.03 and loss["ci"][0] > 0))
    return res


def report(out):
    data = np.load(out / "scores.npz", allow_pickle=False)
    steps = {s: data[f"seed{s}"] for s in SEEDS}
    meta = json.loads(str(data["meta"]))
    res = analyze(steps, [set(c) for c in meta["chain"]], meta["group"])
    (out / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


# ---------------------------------------------------------------- run

def main():
    run(sys.executable, "-m", "pip", "install", "-q", "transformers==5.24.1")  # as in exp19, exp25 and exp26
    import torch
    import transformers
    from safetensors.torch import load_file
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    assert torch.cuda.is_available(), "turn the GPU on"
    started = time.time()
    work = Path("/tmp/exp32_" + PIN[:7])
    work.mkdir(exist_ok=True)
    if not (work / ".git").exists():
        run("git", "-C", str(work), "init", "-q")
    run("git", "-C", str(work), "fetch", "-q", "--depth=1", "https://github.com/arnml/qualiusp2026.git", PIN)
    run("git", "-C", str(work), "checkout", "-q", "FETCH_HEAD")
    exp = work / "experiments"
    sys.path[:0] = [str(exp / d) for d in ("exp26_answer_control", "exp25_oracle_bridge", "exp12_matched_control")]
    import exp25_kaggle as x
    import exp26_kaggle as y
    from data import chain, paragraphs_of

    found = list(Path("/kaggle/input").rglob("a1/model.safetensors"))
    assert len(found) == 1, found
    a1 = found[0].parent
    models = a1.parent / "models"
    assert sha(a1 / "model.safetensors") == x.A1_SHA
    out = Path("/kaggle/working/exp32")
    out.mkdir(exist_ok=True)

    train = Path("/tmp") / x.TRAIN_NAME
    if not train.exists() or sha(train) != x.TRAIN_SHA:
        run("curl", "-fsSL", "--retry", "3", "-o", str(train), x.TRAIN_URL)
    assert sha(train) == x.TRAIN_SHA
    with train.open(encoding="utf8") as fh:
        everything = [json.loads(line) for line in fh]
    long_hops = x.select(everything, exp)
    assert [r["id"] for r in long_hops] == [i for i, _ in json.loads((exp / "exp25_oracle_bridge/results/allocation.json").read_bytes())]
    chosen = long_hops + two_hop(everything, exp, long_hops, x.linked_groups)
    group = x.linked_groups(chosen)
    rows = [dict(q=r["question"], p=paragraphs_of(r)[1], chain=chain(r)) for r in chosen]
    assert all(len(r["p"]) == CANDIDATES for r in rows)
    print("questions", len(rows), "linked groups", len(set(group)), flush=True)

    hashes = json.loads((exp / "exp19_evidence_controls/results/run.json").read_bytes())["hashes"]
    tok = AutoTokenizer.from_pretrained(str(a1))
    model = AutoModelForSequenceClassification.from_pretrained(str(a1)).eval().cuda()
    tokens = {}

    @torch.inference_mode()
    def score(pairs, batch=128):
        for p in {p for _, p in pairs} - tokens.keys():
            tokens[p] = len(tok(p, add_special_tokens=False)["input_ids"])
        scores = np.full(len(pairs), np.nan)
        for mode, idx in y.batches([len(q) + len(p) for q, p in pairs], [tokens[p] for _, p in pairs], batch):
            enc = tok([pairs[i][0] for i in idx], [pairs[i][1] for i in idx], truncation=mode, max_length=512,
                      padding=True, return_tensors="pt")
            scores[idx] = model(**enc.to("cuda")).logits.float().view(-1).cpu().numpy()
        assert np.isfinite(scores).all()
        return scores

    saved = {}
    for s in SEEDS:
        f = models / f"evidence_s{s}" / "model" / "model.safetensors"
        assert sha(f) == hashes[f"evidence_s{s}"], f
        missing, unexpected = model.load_state_dict({k: v.float() for k, v in load_file(str(f)).items()}, strict=False)
        assert not unexpected and all("position_ids" in k for k in missing)
        saved[f"seed{s}"] = trajectory(score, rows)
        meta = dict(ids=[r["id"] for r in chosen], chain=[r["chain"] for r in rows], group=group)
        np.savez_compressed(out / "scores.npz", meta=json.dumps(meta), **saved)
        print("scored seed", s, round(time.time() - started), "s", flush=True)
    report(out)
    info = dict(pin=PIN, versions=[sys.version.split()[0], torch.__version__, transformers.__version__, np.__version__],
                gpu=torch.cuda.get_device_name(0), start=started, end=time.time(), scores_sha256=sha(out / "scores.npz"),
                script_sha256=sha(__file__) if "__file__" in globals() and Path(__file__).exists() else None)
    (out / "run.json").write_text(json.dumps(info, indent=1) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "analyze":
        report(Path(sys.argv[2]))
    else:
        main()
