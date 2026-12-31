"""Experiment 35: exp32's rank-16-trained-directly against full fine-tuning, both with the learning rate tuned alike.

The data, the model changes and the training and scoring code are exp32's, imported from the pinned commit. This file
adds the rate search and the held-out questions. Rules in PROTOCOL.md; the analysis is analyze.py.
Outputs in /kaggle/working/exp35_<pin>.
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PIN = "b72b6fde92d36a8cb9fe9aedab27824c42d639e8"
DEV_SHA = "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b"
SMOKE = False
DEADLINE = 25200  # seconds after the start: no task is launched that would not fit, none outlives it
ARCHS = ("hotpot_minilm6", "minilm6", "minilm12", "tinybert")
ARMS = ("direct16", "continued")
SEEDS = (0,) if SMOKE else (0, 1, 2)
RECIPE = 2e-5
LADDER = (1e-6, 3e-6, 1e-5, 2e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)
START = dict(direct16=(1e-4, 3e-4, 1e-3), continued=(2e-5, 1e-4, 3e-4, 1e-3))  # 2e-5 is the recipe rate
# seconds per task on one T4, from the run of exp32, used only to admit tasks: (select, q, run)
SECONDS = dict(hotpot_minilm6=(325, 55, 450), minilm6=(325, 220, 450), minilm12=(615, 405, 850), tinybert=(60, 50, 110))
SLACK = 1.25
WORK = Path("/tmp/exp35_work")
OUT = Path("/kaggle/working") / ("exp35_" + PIN[:7])


def wanted(arm, scores):
    """The rates still to try, given {rate: exact on the selection questions} of the rates tried: first the starting
    ones, then the ladder neighbours of the best rate (a tie takes the smaller) until both are tried."""
    missing = [v for v in START[arm] if v not in scores]
    if missing:
        return missing
    i = LADDER.index(chosen(scores))
    return [LADDER[j] for j in (i - 1, i + 1) if 0 <= j < len(LADDER) and LADDER[j] not in scores]


def chosen(scores):
    return max(scores, key=lambda v: (scores[v], -v))


def select_key(arch, arm, lr):
    return f"select {arch} {arm} {lr:g}"


def next_tasks(state, done, failed, running=()):
    """Every task that can start, as (key, arguments), in launch order: one-shot fits, rate search, then the runs of a
    model whose search is over for both arms, with no fit of it still running. Last, as a reference, full fine-tuning
    at the recipe rate where another rate was chosen."""
    ready = [(f"q {a} {s}", ("q", a, s, "", 0)) for a in state["archs"] for s in state["seeds"]]
    reference = []
    for a in state["archs"]:
        if f"q {a} 0" not in done:
            continue
        picks = {}
        for arm in ARMS:
            keys = {v: select_key(a, arm, v) for v in LADDER}
            if any(k in failed for k in keys.values()):
                break
            scores = {v: state["score"][keys[v]] for v in LADDER if keys[v] in done}
            left = wanted(arm, scores)
            ready += [(keys[v], ("select", a, 0, arm, v)) for v in left]
            if not left and not any(k in running for k in keys.values()):
                picks[arm] = chosen(scores)
        if len(picks) == len(ARMS):
            ready += [(f"run {a} {s} {arm}", ("run", a, s, arm, picks[arm]))
                      for s in state["seeds"] for arm in ARMS if f"q {a} {s}" in done]
            if picks["continued"] != RECIPE:
                reference += [(f"ref {a} {s}", ("ref", a, s, "continued", RECIPE))
                              for s in state["seeds"] if f"q {a} {s}" in done]
    ready += reference
    return [t for t in ready if t[0] not in done | failed]


def estimate(args):
    select, q, run = SECONDS[args[1]]
    return dict(select=select, q=q, run=run, ref=run)[args[0]]


def schedule(gpus, launch, clock, deadline, score, archs=ARCHS, seeds=SEEDS, wait=lambda: time.sleep(5),
             note=lambda s: None):
    """One task per GPU. launch(gpu, arguments) returns an object with poll() and kill(); score(arguments) reads the
    result of a finished selection task. A failed selection stops its model."""
    state = dict(archs=archs, seeds=seeds, score={})
    running, done, failed, seconds = {}, set(), set(), {}
    report = lambda: dict(done=sorted(done), failed=sorted(failed), seconds=dict(seconds))
    while True:
        for gpu, (key, args, proc, t0) in list(running.items()):
            code = proc.poll()
            if code is None and clock() >= deadline:
                proc.kill()
                code = "killed at the deadline"
            if code is not None:
                del running[gpu]
                seconds[key] = round(clock() - t0)
                if code == 0 and args[0] == "select":
                    state["score"][key] = score(args)
                (done if code == 0 else failed).add(key)
                print(f"task {key}: code {code}, {seconds[key]} s, at {clock():.0f} s", flush=True)
                note(report())
        busy = {v[0] for v in running.values()}
        for gpu in range(gpus):
            if gpu in running:
                continue
            ready = next((t for t in next_tasks(state, done, failed, busy)
                          if t[0] not in busy and clock() + SLACK * estimate(t[1]) <= deadline), None)
            if ready:
                running[gpu] = (ready[0], ready[1], launch(gpu, ready[1]), clock())
                busy.add(ready[0])
        if not running:
            return report()
        wait()


def modules():
    cfg = json.loads((WORK / "config.json").read_bytes())
    sys.path.insert(0, str(Path(cfg["repo"]) / "experiments/exp32_direct_lowrank"))
    import exp32_kaggle as e

    e.WORK, e.SMOKE = WORK, SMOKE
    return e


def task(kind, arch, seed, arm, lr):
    import torch

    e = modules()

    class Context(e.Context):
        def __init__(self):
            super().__init__()
            from data import chain, paragraphs_of

            ids = [i for i, _ in json.loads((self.exp / "exp35_fair_tuning/heldout.json").read_bytes())["heldout"]]
            if SMOKE:
                ids = ids[:4]
            with open(json.loads((WORK / "config.json").read_bytes())["held_file"], encoding="utf8") as fh:
                by = {r["id"]: r for r in map(json.loads, fh)}
            self.held = [dict(q=by[i]["question"], p=paragraphs_of(by[i])[1], chain=chain(by[i])) for i in ids]
            assert all(len(r["p"]) == 20 and len(r["chain"]) == 2 for r in self.held)
            self.held_hash = hashlib.sha256(json.dumps(ids).encode()).hexdigest()

    c = Context()
    base = dict(arch=arch, seed=seed, pin=PIN, smoke=SMOKE, held_hash=c.held_hash, pair_hash=c.pair_hash)
    model, tok = c.load(arch)
    path = e.one_shot_path(arch, seed)
    if kind == "q":  # the one-shot selector, as in exp32
        if arch == "hotpot_minilm6":
            from safetensors.torch import load_file

            tag = f"question_only_s{seed}"
            f = c.a1.parent / "models" / tag / "model" / "model.safetensors"
            assert e.sha(f) == json.loads((c.exp / "exp19_evidence_controls/results/run.json").read_bytes())["hashes"][tag]
            missing, unexpected = model.load_state_dict(load_file(str(f)), strict=False)
            assert not unexpected and all("position_ids" in k for k in missing), (missing, unexpected)
        else:
            c.train(model, tok, "question_only", seed, label=f"{arch} q s{seed}")
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, path)
        return
    model.load_state_dict(torch.load(path, map_location="cuda"))
    if arm == "direct16":
        loss = c.train(model, tok, "evidence", seed, lr, label=f"{arch} {arm} s{seed} lr {lr:g}")
    else:  # every weight at the one rate under trial: the recipe rate of exp32's train is replaced
        e.LR = lr
        loss = c.train(model, tok, "evidence", seed, None, label=f"{arch} {arm} s{seed} lr {lr:g}")
    rows = c.dev if kind == "select" else c.held
    diverged = False
    try:
        ranks = e.worst(c.iterative(model, tok, rows), rows)
    except AssertionError:  # exp32 asserts finite scores: a diverged fit of the search must not stop the model
        assert kind == "select"
        ranks, diverged = [21] * len(rows), True
    name = "recipe" if kind == "ref" else arm
    value = -1.0 if diverged else e.exact(ranks, rows)  # a diverged rate can never be chosen
    rec = dict(base, model=name, lr=lr, loss=loss, exact=value, n=len(rows), diverged=diverged)
    print(f"done {kind} {arch} {arm} s{seed} lr {lr:g} exact {rec['exact']:.4f}", flush=True)
    if kind == "select":
        (OUT / f"select_{arch}_{arm}_{lr:g}.json").write_text(json.dumps(rec) + "\n")
    else:
        (OUT / f"raw_{arch}_s{seed}_{name}.jsonl").write_text(json.dumps(dict(rec, iterative=ranks)) + "\n")


def main():
    run = lambda *a: subprocess.run(a, check=True)
    started = time.time()
    run(sys.executable, "-m", "pip", "install", "-q", "transformers==5.24.1")  # as in exp31 and exp32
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

    train_file, held_file = WORK / x.TRAIN_NAME, WORK / x.TRAIN_NAME.replace("train", "dev")
    for path, url in ((train_file, x.TRAIN_URL), (held_file, x.TRAIN_URL.replace("train", "dev"))):
        if not path.exists():
            run("curl", "-fsSL", "--retry", "3", "-o", str(path), url)
    assert hashlib.sha256(train_file.read_bytes()).hexdigest() == x.TRAIN_SHA
    assert hashlib.sha256(held_file.read_bytes()).hexdigest() == DEV_SHA
    found = list(Path("/kaggle/input").rglob("a1/model.safetensors"))
    assert len(found) == 1 and hashlib.sha256(found[0].read_bytes()).hexdigest() == x.A1_SHA, found
    (WORK / "config.json").write_text(json.dumps(
        dict(repo=str(repo), train_file=str(train_file), held_file=str(held_file), a1=str(found[0].parent))))

    def launch(gpu, args):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2")
        return subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "task", *map(str, args)], env=env)

    score = lambda args: json.loads((OUT / f"select_{args[1]}_{args[3]}_{args[4]:g}.json").read_bytes())["exact"]
    begun = time.monotonic()
    note = lambda s: (OUT / "progress.json").write_text(json.dumps(s, indent=1) + "\n")
    got = schedule(2, launch, lambda: time.monotonic() - begun, DEADLINE, score, note=note)
    meta = dict(got, pin=PIN, smoke=SMOKE, deadline=DEADLINE, gpu=torch.cuda.get_device_name(0),
                versions=[sys.version.split()[0], torch.__version__, transformers.__version__],
                start=started, end=time.time(),
                raw={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(OUT.glob("raw_*.jsonl"))})
    (OUT / "run.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "task":
        kind, arch, seed, arm, lr = sys.argv[2:7]
        task(kind, arch, int(seed), arm, float(lr))
    else:
        main()
