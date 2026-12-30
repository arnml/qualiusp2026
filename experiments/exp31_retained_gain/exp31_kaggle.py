"""Experiment 31: how much of the gain over one-shot selection does a low-rank graft keep?

One Kaggle script, run as two kernels that differ only in ARCHS. Fetches the repository at the registration commit (data
code, allocation) and the pinned MuSiQue training file. For "hotpot_minilm6" it loads the Sel-Question and Sel-Evidence
selectors of exp19; for each public model it fits both. It builds the grafts and scores them. Raw outcomes only; the
analysis is analyze.py. Rules in PROTOCOL.md. Outputs in /kaggle/working/exp31_<pin>.
"""
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PIN = "047bb48c86c5632a301bbc06cd10fab166452cad"
SMOKE = False  # the smoke kernel sets this to True: tiny sizes, one seed, no result
ARCHS = ("hotpot_minilm6", "minilm6", "minilm12", "tinybert")  # the second kernel has ("electra",)
MODELS = {  # pinned revisions of the public MS MARCO cross-encoders
    "minilm6": ("cross-encoder/ms-marco-MiniLM-L6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a"),
    "minilm12": ("cross-encoder/ms-marco-MiniLM-L12-v2", "7b0235231ca2674cb8ca8f022859a6eba2b1c968"),
    "tinybert": ("cross-encoder/ms-marco-TinyBERT-L2-v2", "81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc"),
    "electra": ("cross-encoder/ms-marco-electra-base", "8b9301757513f8a695920c334c3a9f365ebeb357"),
}
SEEDS = (0,) if SMOKE else (0, 1, 2)
VARIANTS = ("question_only", "evidence", "rank2", "rank16", "random_tail")
STEPS, BATCH, LR, MAX_LEN, SCORE_BATCH = 4, 16, 2e-5, 512, 128


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(*args):
    subprocess.run(args, check=True)


def variants(q, e, seed):
    """Weights of every variant, as in exp21: every graft takes the full change of biases, normalization and matrices
    with a side of 1 or 2. random_tail keeps components 1 and 2 and puts random directions, orthogonal to them, with the
    singular values of components 3 to 16 (the control of exp21)."""
    import torch

    d = {n: e[n] - q[n] for n in q}
    svd = {n: torch.linalg.svd(d[n], full_matrices=False) for n in d if d[n].dim() == 2 and min(d[n].shape) > 2}
    assert svd and all(min(d[n].shape) > 16 for n in svd)

    def part(n, r):
        U, S, V = svd[n]
        return (U[:, :r] * S[:r]) @ V[:r]

    def build(f):
        return {n: q[n] + (f(n) if n in svd else d[n]) for n in q}

    g = torch.Generator().manual_seed(3100 + seed)

    def tail(n):
        U, S, V = svd[n]

        def basis(rows_, avoid):
            R = torch.randn(rows_, 14, generator=g)
            for _ in range(2):
                R = torch.linalg.qr(R - avoid @ (avoid.T @ R)).Q
            return R

        return part(n, 2) + (basis(U.shape[0], U[:, :2]) * S[2:16]) @ basis(V.shape[1], V[:2].T).T

    yield "question_only", q
    yield "evidence", e
    yield "rank2", build(lambda n: part(n, 2))
    yield "rank16", build(lambda n: part(n, 16))
    yield "random_tail", build(tail)


def main():
    run(sys.executable, "-m", "pip", "install", "-q", "transformers==5.24.1")  # as in exp19
    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    started = time.time()
    clock = lambda: round(time.time() - started)
    device = "cuda"
    assert torch.cuda.is_available(), "turn the GPU on"
    work = Path("/tmp/exp31_" + PIN[:7])
    work.mkdir(exist_ok=True)
    if not (work / ".git").exists():
        run("git", "-C", str(work), "init", "-q")
    run("git", "-C", str(work), "fetch", "-q", "--depth=1", "https://github.com/arnml/qualiusp2026.git", PIN)
    run("git", "-C", str(work), "checkout", "-q", "FETCH_HEAD")
    exp = work / "experiments"
    out = Path("/kaggle/working") / ("exp31_" + PIN[:7])
    out.mkdir(exist_ok=True, parents=True)
    sys.path[:0] = [str(exp / "exp25_oracle_bridge"), str(exp / "exp12_matched_control")]
    import exp25_kaggle as x
    import train as exp12
    from data import chain, paragraphs_of, query

    train_file = Path("/tmp") / x.TRAIN_NAME
    if not train_file.exists() or sha(train_file) != x.TRAIN_SHA:
        run("curl", "-fsSL", "--retry", "3", "-o", str(train_file), x.TRAIN_URL)
    assert sha(train_file) == x.TRAIN_SHA
    a1 = None
    if "hotpot_minilm6" in ARCHS:
        found = list(Path("/kaggle/input").rglob("a1/model.safetensors"))
        assert len(found) == 1 and sha(found[0]) == x.A1_SHA, found
        a1 = found[0].parent
        vocab = json.loads((a1 / "tokenizer.json").read_bytes())["model"]["vocab"]  # as checked in exp21
        assert hashlib.sha256(json.dumps(vocab, sort_keys=True).encode()).hexdigest() == "f21ba7d9e039a58203c4dcbab3b89aacd44946d8dba15c12b61666cf93b786c1"
    with train_file.open(encoding="utf8") as fh:
        by = {r["id"]: r for r in map(json.loads, fh)}

    # the 1,000 questions of exp12 and exp19, in the same order, and the 870 of exp21
    pool = json.loads((exp / "exp12_matched_control/split_ids.json").read_bytes())["train"]
    fitting = [by[pool[i]] for i in sorted(np.random.default_rng(9).permutation(len(pool))[:1000])]
    ids = [i for i, _ in json.loads((exp / "exp31_retained_gain/allocation.json").read_bytes())["test"]]
    if SMOKE:
        fitting, ids = fitting[:8], ids[:2] + ids[-2:]
    atoms = {z["id"] for r in fitting for z in r["question_decomposition"]}
    assert not {z["id"] for i in ids for z in by[i]["question_decomposition"]} & atoms
    pairs = dict(question_only=exp12.examples(fitting, "ctrl"), evidence=exp12.examples(fitting, "iter"))
    assert [a[1:] for a in pairs["question_only"]] == [a[1:] for a in pairs["evidence"]]
    rows = [dict(q=by[i]["question"], p=paragraphs_of(by[i])[1], chain=chain(by[i])) for i in ids]
    assert all(len(r["p"]) == 20 for r in rows)
    pair_hash = hashlib.sha256(json.dumps(pairs).encode()).hexdigest()
    assert SMOKE or len(pairs["evidence"]) == 18101
    lengths = {}  # tokenizer of the current model: passage -> length

    def encode(tok, qs, ps):
        """Truncation chosen pair by pair (exp26), so a pair is encoded the same way in any batch."""
        got = []
        for q, p in zip(qs, ps):
            if p not in lengths:
                lengths[p] = len(tok(p, add_special_tokens=False)["input_ids"])
            mode = "longest_first" if lengths[p] > MAX_LEN - 12 else "only_first"
            got.append(tok(q, p, truncation=mode, max_length=MAX_LEN))
        return tok.pad(got, return_tensors="pt")
    ids_hash = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    print("fitting pairs", len(pairs["evidence"]), "evaluation", len(rows), flush=True)

    def fit(arch, kind, seed, tok, path):
        """One epoch with the exp12 recipe, from the public model."""
        torch.manual_seed(seed)
        model, info = AutoModelForSequenceClassification.from_pretrained(str(path), output_loading_info=True)
        assert not info["missing_keys"] and not info["mismatched_keys"] and model.config.num_labels == 1, info
        model = model.float().to(device)
        data = pairs[kind]
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
        total = math.ceil(len(data) / BATCH)
        warm = max(1, int(0.1 * total))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (total - s) / max(1, total - warm)))
        order = list(range(len(data)))
        random.Random(seed).shuffle(order)
        model.train()
        for step in range(total):
            q, p, y = zip(*(data[i] for i in order[step * BATCH : (step + 1) * BATCH]))
            z = model(**encode(tok, list(q), list(p)).to(device)).logits.squeeze(-1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z, torch.tensor(y, device=device, dtype=z.dtype))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 250 == 0 or step == total - 1:
                print(f"  {arch} {kind} s{seed} step {step}/{total} loss {loss.item():.4f} {clock()} s", flush=True)
        state = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items() if v.is_floating_point()}
        return state

    @torch.inference_mode()
    def score(model, tok, asked):
        order = sorted(range(len(asked)), key=lambda i: len(asked[i][0]) + len(asked[i][1]))
        got = np.empty(len(asked))
        for s in range(0, len(order), SCORE_BATCH):
            idx = order[s : s + SCORE_BATCH]
            enc = encode(tok, [asked[i][0] for i in idx], [asked[i][1] for i in idx]).to(device)
            got[idx] = model(**enc).logits.float().view(-1).cpu().numpy()
        assert np.isfinite(got).all()
        return got

    def ranked(model, tok, given, pools):
        asked = [(query(r["q"], [r["p"][i] for i in g]), r["p"][j]) for r, g, pool in zip(rows, given, pools) for j in pool]
        z, k, got = score(model, tok, asked), 0, []
        for pool in pools:
            s = z[k : k + len(pool)]
            k += len(pool)
            got.append([pool[i] for i in sorted(range(len(pool)), key=lambda i: (-s[i], pool[i]))])
        return got

    def iterative(model, tok):
        picked, rest = [[] for _ in rows], [list(range(20)) for _ in rows]
        for step in range(STEPS):
            tails = []
            for i, o in enumerate(ranked(model, tok, picked, rest)):
                picked[i], tail = picked[i] + [o[0]], o[1:]
                tails.append(tail)
            rest = [sorted(t) for t in tails]
        return [p + t for p, t in zip(picked, tails)]

    def worst(orders):
        """Rank, from 1, of the worst-placed support: every support is in the top k if this is at most k."""
        assert all(sorted(o) == list(range(20)) for o in orders)
        return [max(o.index(i) for i in r["chain"]) + 1 for o, r in zip(orders, rows)]

    from safetensors.torch import load_file

    hashes = json.loads((exp / "exp19_evidence_controls/results/run.json").read_bytes())["hashes"]

    def saved(tag):
        f = a1.parent / "models" / tag / "model" / "model.safetensors"
        assert sha(f) == hashes[tag], f
        return {k: v.float() for k, v in load_file(str(f)).items() if v.is_floating_point()}

    for arch in ARCHS:
        if arch == "hotpot_minilm6":
            path = str(a1)
        else:
            from huggingface_hub import snapshot_download

            repo, revision = MODELS[arch]
            path = snapshot_download(repo, revision=revision, allow_patterns=["*.json", "*.txt", "model.safetensors"])
        tok = AutoTokenizer.from_pretrained(path)
        lengths.clear()
        for seed in SEEDS:
            if arch == "hotpot_minilm6":
                q, e = saved(f"question_only_s{seed}"), saved(f"evidence_s{seed}")
                want = {n: v.shape for n, v in AutoModelForSequenceClassification.from_pretrained(path).state_dict().items()
                        if v.is_floating_point()}
                assert {n: v.shape for n, v in q.items()} == want == {n: v.shape for n, v in e.items()}
            else:
                q = fit(arch, "question_only", seed, tok, path)
                e = fit(arch, "evidence", seed, tok, path)
            model = AutoModelForSequenceClassification.from_pretrained(path).float().to(device).eval()
            records = []
            for name, sd in variants(q, e, seed):
                missing, unexpected = model.load_state_dict(sd, strict=False)
                assert not unexpected and all("position_ids" in k for k in missing), missing
                rec = dict(arch=arch, seed=seed, model=name, pin=PIN, smoke=SMOKE, ids_hash=ids_hash, pair_hash=pair_hash,
                           iterative=worst(iterative(model, tok)),
                           oneshot=worst(ranked(model, tok, [[]] * len(rows), [list(range(20))] * len(rows))))
                records.append(rec)
                exact = np.mean([w <= len(r["chain"]) for w, r in zip(rec["iterative"], rows)])
                print("scored", arch, seed, name, "exact", round(float(exact), 4), clock(), "s", flush=True)
            (out / f"raw_{arch}_s{seed}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    meta = dict(pin=PIN, pair_hash=pair_hash, ids=ids, models={a: MODELS.get(a, 'exp19 checkpoints') for a in ARCHS}, archs=ARCHS, smoke=SMOKE, versions=[sys.version.split()[0], torch.__version__, transformers.__version__, np.__version__],
                gpu=torch.cuda.get_device_name(0), start=started, end=time.time(),
                raw={f.name: sha(f) for f in sorted(out.glob("raw_*.jsonl"))})
    (out / "run.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
