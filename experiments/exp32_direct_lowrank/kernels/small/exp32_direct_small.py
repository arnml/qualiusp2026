"""Experiment 32: train the rank-16 change directly on the one-shot selector.

One Kaggle script for two kernels that differ only in ARCHS and DEADLINE. The parent process fetches the repository at
the registration commit and runs one task per GPU in subprocesses. Raw outcomes only; the analysis is analyze.py.
Rules in PROTOCOL.md. Outputs in /kaggle/working/exp32_<pin>.
"""
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PIN = "8789abec39081d7f09f649bc0defbac2f2e1f0c3"
SMOKE = False  # the smoke kernel sets this to True: tiny sizes, one seed, no result
ARCHS = ("hotpot_minilm6", "minilm6", "minilm12", "tinybert")  # the second kernel has ("electra",)
DEADLINE = 16200  # seconds after the start: no task is launched that would not fit, none outlives it
MODELS = {  # pinned revisions of the public MS MARCO cross-encoders, as in exp31
    "minilm6": ("cross-encoder/ms-marco-MiniLM-L6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a"),
    "minilm12": ("cross-encoder/ms-marco-MiniLM-L12-v2", "7b0235231ca2674cb8ca8f022859a6eba2b1c968"),
    "tinybert": ("cross-encoder/ms-marco-TinyBERT-L2-v2", "81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc"),
    "electra": ("cross-encoder/ms-marco-electra-base", "8b9301757513f8a695920c334c3a9f365ebeb357"),
}
SEEDS = (0,) if SMOKE else (0, 1, 2)
ARMS = ("direct16", "direct16_question", "continued")  # in the order they are run
LRS = (1e-4, 1e-3) if SMOKE else (1e-4, 3e-4, 1e-3)  # learning rates of the low-rank factors
RANK, STEPS, BATCH, LR, MAX_LEN, SCORE_BATCH = 16, 4, 16, 2e-5, 512, 128
# seconds per task on one T4, from the logs of exp31, used only to admit tasks: (select, q, direct16 or continued, question)
SECONDS = dict(hotpot_minilm6=(370, 100, 520, 390), minilm6=(370, 280, 520, 390), minilm12=(680, 490, 940, 700),
               tinybert=(100, 100, 130, 125), electra=(1730, 1280, 2420, 1840))
SLACK = 1.25
WORK = Path("/tmp/exp32_work")
OUT = Path("/kaggle/working") / ("exp32_" + PIN[:7])


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def add_low_rank(model, rank, seed):
    """W = W0 + B A on every matrix with both sides above 2, W0 frozen. Everything else (biases, normalization and the
    matrices with a side of 1 or 2) stays trainable in full, as in the grafts of exp21 and exp31. B starts at zero, so
    the model starts as the one-shot selector. Returns the factors."""
    import torch
    from torch.nn.utils import parametrize

    class Change(torch.nn.Module):
        def __init__(self, m, n):
            super().__init__()
            self.A = torch.nn.Parameter(torch.empty(rank, n))
            self.B = torch.nn.Parameter(torch.zeros(m, rank))
            torch.nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

        def forward(self, w):
            return w + self.B @ self.A

    torch.manual_seed(seed)
    found = [n for n, p in model.named_parameters() if p.dim() == 2 and min(p.shape) > 2]
    assert found and all(min(model.get_parameter(n).shape) > rank for n in found)
    factors = []
    for name in found:
        owner, leaf = name.rsplit(".", 1)
        module = model.get_submodule(owner)
        weight = getattr(module, leaf)
        change = Change(*weight.shape).to(weight.device)
        parametrize.register_parametrization(module, leaf, change, unsafe=True)
        module.parametrizations[leaf].original.requires_grad_(False)
        factors += [change.A, change.B]
    return factors


def merge_low_rank(model):
    from torch.nn.utils import parametrize

    for module in list(model.modules()):
        if parametrize.is_parametrized(module):
            for leaf in list(module.parametrizations):
                parametrize.remove_parametrizations(module, leaf, leave_parametrized=True)


class Context:
    """What every task needs: the data, built as in exp31."""

    def __init__(self):
        cfg = json.loads((WORK / "config.json").read_bytes())
        self.exp = WORK / "repo/experiments"
        sys.path[:0] = [str(self.exp / "exp25_oracle_bridge"), str(self.exp / "exp12_matched_control")]
        import train as exp12
        from data import chain, paragraphs_of, query

        self.query = query
        self.a1 = Path(cfg["a1"]) if cfg["a1"] else None
        with open(cfg["train_file"], encoding="utf8") as fh:
            by = {r["id"]: r for r in map(json.loads, fh)}
        read = lambda name: json.loads((self.exp / name).read_bytes())
        pool = read("exp12_matched_control/split_ids.json")["train"]
        fitting = [by[pool[i]] for i in sorted(np.random.default_rng(9).permutation(len(pool))[:1000])]
        ids = [i for i, _ in read("exp31_retained_gain/allocation.json")["test"]]
        dev = read("exp32_direct_lowrank/dev.json")["dev"]
        if SMOKE:
            fitting, ids, dev = fitting[:8], ids[:2] + ids[-2:], dev[:4]
        atoms = lambda q: {z["id"] for r in q for z in r["question_decomposition"]}
        assert not atoms(fitting) & atoms(by[i] for i in ids + dev) and not set(ids) & set(dev)
        self.pairs = dict(question_only=exp12.examples(fitting, "ctrl"), evidence=exp12.examples(fitting, "iter"))
        assert [a[1:] for a in self.pairs["question_only"]] == [a[1:] for a in self.pairs["evidence"]]
        assert SMOKE or len(self.pairs["evidence"]) == 18101
        rows = lambda wanted: [dict(q=by[i]["question"], p=paragraphs_of(by[i])[1], chain=chain(by[i])) for i in wanted]
        self.test, self.dev = rows(ids), rows(dev)
        assert all(len(r["p"]) == 20 for r in self.test + self.dev)
        self.ids_hash = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        self.pair_hash = hashlib.sha256(json.dumps(self.pairs).encode()).hexdigest()
        assert SMOKE or self.pair_hash == read("exp31_retained_gain/results/run_small.json")["pair_hash"]
        self.lengths = {}

    def encode(self, tok, qs, ps):
        """As in exp31: truncation chosen pair by pair."""
        got = []
        for q, p in zip(qs, ps):
            if p not in self.lengths:
                self.lengths[p] = len(tok(p, add_special_tokens=False)["input_ids"])
            mode = "longest_first" if self.lengths[p] > MAX_LEN - 12 else "only_first"
            got.append(tok(q, p, truncation=mode, max_length=MAX_LEN))
        return tok.pad(got, return_tensors="pt")

    def public_path(self, arch):
        if arch == "hotpot_minilm6":
            return str(self.a1)
        from huggingface_hub import snapshot_download

        repo, revision = MODELS[arch]
        return snapshot_download(repo, revision=revision, allow_patterns=["*.json", "*.txt", "model.safetensors"])

    def load(self, arch):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        path = self.public_path(arch)
        model, info = AutoModelForSequenceClassification.from_pretrained(path, output_loading_info=True)
        assert not info["missing_keys"] and not info["mismatched_keys"] and model.config.num_labels == 1, info
        return model.float().to(torch.device("cuda")), AutoTokenizer.from_pretrained(path)

    def train(self, model, tok, kind, seed, factor_lr=None, label=""):
        """One epoch with the exp12 recipe (as in exp31). With factor_lr, the low-rank factors take that rate and the
        parameters trained in full keep the rate of the recipe."""
        import torch

        data = self.pairs[kind]
        factors = add_low_rank(model, RANK, seed) if factor_lr else []
        torch.manual_seed(seed)
        ours = {id(p) for p in factors}
        rest = [p for p in model.parameters() if p.requires_grad and id(p) not in ours]
        groups = [dict(params=rest, lr=LR)] + ([dict(params=factors, lr=factor_lr)] if factors else [])
        opt = torch.optim.AdamW(groups, weight_decay=0.01)
        total = math.ceil(len(data) / BATCH)
        warm = max(1, int(0.1 * total))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (total - s) / max(1, total - warm)))
        order = list(range(len(data)))
        random.Random(seed).shuffle(order)
        model.train()
        losses = []
        for step in range(total):
            q, p, y = zip(*(data[i] for i in order[step * BATCH : (step + 1) * BATCH]))
            z = model(**self.encode(tok, list(q), list(p)).to("cuda")).logits.squeeze(-1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z, torch.tensor(y, device="cuda", dtype=z.dtype))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(rest + factors, 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
            if step % 250 == 0 or step == total - 1:
                print(f"  {label} step {step}/{total} loss {loss.item():.4f}", flush=True)
        if factors:
            merge_low_rank(model)
        model.eval()
        return float(np.mean(losses[-100:]))

    def ranked(self, model, tok, rows, given, pools):
        import torch

        asked = [(self.query(r["q"], [r["p"][i] for i in g]), r["p"][j]) for r, g, pool in zip(rows, given, pools) for j in pool]
        order = sorted(range(len(asked)), key=lambda i: len(asked[i][0]) + len(asked[i][1]))
        z = np.empty(len(asked))
        with torch.inference_mode():
            for s in range(0, len(order), SCORE_BATCH):
                idx = order[s : s + SCORE_BATCH]
                enc = self.encode(tok, [asked[i][0] for i in idx], [asked[i][1] for i in idx]).to("cuda")
                z[idx] = model(**enc).logits.float().view(-1).cpu().numpy()
        assert np.isfinite(z).all()
        k, got = 0, []
        for pool in pools:
            s = z[k : k + len(pool)]
            k += len(pool)
            got.append([pool[i] for i in sorted(range(len(pool)), key=lambda i: (-s[i], pool[i]))])
        return got

    def iterative(self, model, tok, rows):
        """The first k picks, k the number of supports, then the others as ordered at the last step: all supports are in
        the first k places exactly when they are under exp31's four steps. Ranks beyond k are not comparable."""
        picked, rest = [[] for _ in rows], [list(range(20)) for _ in rows]
        tails = [None] * len(rows)
        for step in range(STEPS):
            live = [i for i, r in enumerate(rows) if step < len(r["chain"])]
            if not live:
                break
            got = self.ranked(model, tok, [rows[i] for i in live], [picked[i] for i in live], [rest[i] for i in live])
            for i, o in zip(live, got):
                picked[i], tails[i] = picked[i] + [o[0]], o[1:]
                rest[i] = sorted(o[1:])
        return [p + t for p, t in zip(picked, tails)]

    def oneshot(self, model, tok, rows):
        return self.ranked(model, tok, rows, [[]] * len(rows), [list(range(20))] * len(rows))


def worst(orders, rows):
    """Rank, from 1, of the worst-placed support: every support is in the top k if this is at most k."""
    assert all(sorted(o) == list(range(20)) for o in orders)
    return [max(o.index(i) for i in r["chain"]) + 1 for o, r in zip(orders, rows)]


def exact(ranks, rows):
    return float(np.mean([w <= len(r["chain"]) for w, r in zip(ranks, rows)]))


def one_shot_path(arch, seed):
    return WORK / f"q_{arch}_s{seed}.pt"


def task(kind, arch, seed, extra):
    import torch

    c = Context()
    base = dict(arch=arch, seed=seed, pin=PIN, smoke=SMOKE, ids_hash=c.ids_hash, pair_hash=c.pair_hash)
    model, tok = c.load(arch)
    if kind == "q":  # the one-shot selector: the exp19 checkpoint, or fitted as in exp31
        if arch == "hotpot_minilm6":
            from safetensors.torch import load_file

            vocab = json.loads((c.a1 / "tokenizer.json").read_bytes())["model"]["vocab"]
            assert hashlib.sha256(json.dumps(vocab, sort_keys=True).encode()).hexdigest() == "f21ba7d9e039a58203c4dcbab3b89aacd44946d8dba15c12b61666cf93b786c1"
            tag = f"question_only_s{seed}"
            f = c.a1.parent / "models" / tag / "model" / "model.safetensors"
            assert sha(f) == json.loads((c.exp / "exp19_evidence_controls/results/run.json").read_bytes())["hashes"][tag]
            missing, unexpected = model.load_state_dict(load_file(str(f)), strict=False)
            assert not unexpected and all("position_ids" in k for k in missing), (missing, unexpected)
            model.float().eval()
        else:
            c.train(model, tok, "question_only", seed, label=f"{arch} q s{seed}")
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, one_shot_path(arch, seed))
        rec = dict(base, model="question_only", oneshot=worst(c.oneshot(model, tok, c.test), c.test))
        print(f"done q {arch} s{seed} one-shot exact {exact(rec['oneshot'], c.test):.4f}", flush=True)
        name = f"raw_{arch}_s{seed}_question_only"
    else:
        model.load_state_dict(torch.load(one_shot_path(arch, seed), map_location="cuda"))
        before = {n: p.detach().clone() for n, p in model.named_parameters() if p.dim() == 2 and min(p.shape) > 2}
        arm = "direct16" if kind == "select" else extra
        pairs = "question_only" if arm == "direct16_question" else "evidence"
        if arm == "continued":
            lr = None
        elif kind == "select":
            lr = float(extra)
        else:  # the rate with the most exact sets on the selection questions; a tie takes the smaller
            got = [json.loads((OUT / f"select_{arch}_{v:g}.json").read_bytes()) for v in LRS]
            lr = max(got, key=lambda g: (g["exact"], -g["lr"]))["lr"]
        trial = lambda v: WORK / f"trial_{arch}_{v:g}.pt"
        kept = kind == "run" and arm == "direct16" and seed == 0
        if kept:
            saved = torch.load(trial(lr), map_location="cuda")
            model.load_state_dict(saved["state"])
            model.eval()
            loss = saved["loss"]
        else:
            loss = c.train(model, tok, pairs, seed, lr, label=f"{arch} {arm} s{seed} lr {lr}")
        if kind == "select":
            torch.save(dict(state={k: v.cpu() for k, v in model.state_dict().items()}, loss=loss), trial(lr))
        if arm != "continued":  # the change is what it claims to be
            name0 = max(before, key=lambda n: before[n].numel())
            S = torch.linalg.svdvals(model.get_parameter(name0).detach() - before[name0])
            assert S[0] > 0 and S[RANK] < 0.01 * S[0], (name0, S[: RANK + 2])
        if kind == "select":
            rec = dict(base, lr=lr, loss=loss, exact=exact(worst(c.iterative(model, tok, c.dev), c.dev), c.dev), n=len(c.dev))
            print(f"done select {arch} lr {lr:g} dev exact {rec['exact']:.4f}", flush=True)
            (OUT / f"select_{arch}_{lr:g}.json").write_text(json.dumps(rec) + "\n")
            return
        rec = dict(base, model=arm, lr=lr, loss=loss, iterative=worst(c.iterative(model, tok, c.test), c.test),
                   oneshot=worst(c.oneshot(model, tok, c.test), c.test))
        print(f"done run {arch} {arm} s{seed} exact {exact(rec['iterative'], c.test):.4f}", flush=True)
        name = f"raw_{arch}_s{seed}_{arm}"
    (OUT / f"{name}.jsonl").write_text(json.dumps(rec) + "\n")


def plan():
    """(key, arguments, keys it waits for), in launch order: both arms of the headline claim, model by model, before the
    continued arm."""
    tasks = [(f"q {a} {s}", ("q", a, s, ""), []) for a in ARCHS for s in SEEDS]
    tasks += [(f"select {a} {v:g}", ("select", a, 0, str(v)), [f"q {a} 0"]) for a in ARCHS for v in LRS]
    for arms in (ARMS[:2], ARMS[2:]):
        for a in ARCHS:
            for arm in arms:
                wait = [] if arm == "continued" else [f"select {a} {v:g}" for v in LRS]
                tasks += [(f"run {a} {s} {arm}", ("run", a, s, arm), [f"q {a} {s}"] + wait) for s in SEEDS]
    return tasks


def estimate(args):
    kind, arch, seed, extra = args
    select, q, direct, question = SECONDS[arch]
    if kind == "select":
        return select
    if kind == "q":
        return q
    if extra == "direct16" and seed == 0:
        return direct / 2  # scoring only
    return question if extra == "direct16_question" else direct


def schedule(tasks, gpus, launch, clock, deadline, wait=lambda: time.sleep(5), note=lambda state: None):
    """One task per GPU. launch(gpu, arguments) returns an object with poll() and kill(). A task is launched only if
    its estimate fits before the deadline, and is killed if it is still running then. A failed task stops those that
    wait for it, not the others."""
    todo, running, done, failed, seconds = list(tasks), {}, set(), set(), {}

    def state():
        return dict(done=sorted(done), failed=sorted(failed),
                    not_run=sorted(t[0] for t in tasks if t[0] not in done | failed), seconds=dict(seconds))

    while True:
        for gpu, (key, proc, t0) in list(running.items()):
            code = proc.poll()
            if code is None and clock() >= deadline:
                proc.kill()
                code = "killed at the deadline"
            if code is not None:
                del running[gpu]
                seconds[key] = round(clock() - t0)
                (done if code == 0 else failed).add(key)
                print(f"task {key}: code {code}, {seconds[key]} s, at {clock():.0f} s", flush=True)
                note(state())
        todo = [t for t in todo if not failed & set(t[2])]
        for gpu in range(gpus):
            if gpu in running:
                continue
            ready = next((t for t in todo if set(t[2]) <= done and clock() + SLACK * estimate(t[1]) <= deadline), None)
            if ready:
                todo.remove(ready)
                running[gpu] = (ready[0], launch(gpu, ready[1]), clock())
        if not running:
            return state()
        wait()


def main():
    run = lambda *a: subprocess.run(a, check=True)
    started = time.time()
    run(sys.executable, "-m", "pip", "install", "-q", "transformers==5.24.1")  # as in exp31
    import torch
    import transformers

    assert torch.cuda.device_count() == 2, "two T4s expected: the budget assumes two tasks at a time"
    repo = WORK / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if not (repo / ".git").exists():
        run("git", "-C", str(repo), "init", "-q")
    run("git", "-C", str(repo), "fetch", "-q", "--depth=1", "https://github.com/arnml/qualiusp2026.git", PIN)
    run("git", "-C", str(repo), "checkout", "-q", "FETCH_HEAD")
    sys.path.insert(0, str(repo / "experiments/exp25_oracle_bridge"))
    import exp25_kaggle as x

    train_file = WORK / x.TRAIN_NAME
    if not train_file.exists() or sha(train_file) != x.TRAIN_SHA:
        run("curl", "-fsSL", "--retry", "3", "-o", str(train_file), x.TRAIN_URL)
    assert sha(train_file) == x.TRAIN_SHA
    a1 = None
    if "hotpot_minilm6" in ARCHS:
        found = list(Path("/kaggle/input").rglob("a1/model.safetensors"))
        assert len(found) == 1 and sha(found[0]) == x.A1_SHA, found
        a1 = str(found[0].parent)
    (WORK / "config.json").write_text(json.dumps(dict(train_file=str(train_file), a1=a1)))

    def launch(gpu, args):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2")
        return subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                                 "task", *map(str, args)], env=env)

    begun = time.monotonic()

    def note(state):
        (OUT / "progress.json").write_text(json.dumps(state, indent=1) + "\n")

    got = schedule(plan(), 2, launch, lambda: time.monotonic() - begun, DEADLINE, note=note)
    meta = dict(got, pin=PIN, smoke=SMOKE, archs=ARCHS, deadline=DEADLINE, gpu=torch.cuda.get_device_name(0),
                versions=[sys.version.split()[0], torch.__version__, transformers.__version__, np.__version__],
                start=started, end=time.time(), raw={f.name: sha(f) for f in sorted(OUT.glob("raw_*.jsonl"))})
    (OUT / "run.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "task":
        kind, arch, seed, extra = (sys.argv[2:] + [""])[:4]
        task(kind, arch, int(seed), extra)
    else:
        main()
