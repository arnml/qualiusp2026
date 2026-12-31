"""Registered analysis. Written before any score. The baselines are the stored raw outcomes of exp31.

uv run python analyze.py results/raw_*.jsonl
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "exp31_retained_gain"
ARCHS = ("hotpot_minilm6", "minilm6", "minilm12", "tinybert", "electra")
SEEDS, DRAWS, MARGIN, MIN_MODELS = (0, 1, 2), 10000, 0.03, 3
TESTS = dict(  # name: (minuend, subtrahend, passes(ci), fails(ci))
    reaches_full=("direct16", "full", lambda c: c[0] > -MARGIN, lambda c: c[1] < -MARGIN),
    reaches_graft=("direct16", "rank16_graft", lambda c: c[0] > -MARGIN, lambda c: c[1] < -MARGIN),
    gains_over_one_shot=("direct16", "one_shot", lambda c: c[0] > MARGIN, lambda c: c[1] < MARGIN),
    evidence_needed=("direct16", "direct16_question", lambda c: c[0] > 0, lambda c: c[1] <= 0),
    rank_does_not_limit=("direct16", "continued", lambda c: c[0] > -MARGIN, lambda c: c[1] < -MARGIN),
    iteration_needed=("direct16", "direct16_own_one_shot", lambda c: c[0] > 0, lambda c: c[1] <= 0),
    beats_question_one_shot=("direct16", "question_one_shot", lambda c: c[0] > 0, lambda c: c[1] <= 0),
)


def analyze_arch(x, group):
    """x[name] is seeds x questions of 0/1 exact sets; a missing arm is absent."""
    group = np.asarray(group)
    n = group.max() + 1
    draws = np.random.default_rng(32).integers(0, n, (DRAWS, n))
    size = np.bincount(group, minlength=n)[draws].sum(1)

    def diff(a, b):
        d = x[a] - x[b]
        boot = np.bincount(group, d.mean(0), n)[draws].sum(1) / size
        return dict(mean=float(d.mean()), ci=np.percentile(boot, [2.5, 97.5]).tolist(), by_seed=d.mean(1).tolist())

    tests = {}
    for name, (a, b, passes, fails) in TESTS.items():
        if a not in x or b not in x:
            tests[name] = dict(status="not run")
            continue
        t = diff(a, b)
        t["status"] = "passes" if passes(t["ci"]) else "fails" if fails(t["ci"]) else "inconclusive"
        tests[name] = t
    reported = {}
    if "refit_one_shot" in x:  # against the one-shot selector the direct arm started from
        reported["over_refit_one_shot"] = diff("direct16", "refit_one_shot")
    if "question_one_shot" in x:  # training pairs by inference: (evidence, iterative - one shot) - (question, the same)
        x = dict(x, a=x["direct16"] - x["direct16_own_one_shot"], b=x["direct16_question"] - x["question_one_shot"])
        reported["training_by_inference"] = diff("a", "b")
        del x["a"], x["b"]
    return dict(exact={m: float(v.mean()) for m, v in x.items()}, tests=tests, reported=reported)


def verdicts(per_arch):
    out = {}
    for name in TESTS:
        got = {a: r["tests"][name]["status"] for a, r in per_arch.items() if r["tests"][name]["status"] != "not run"}
        out[name] = dict(by_model=got, not_run=[a for a in ARCHS if a not in got], verdict="not testable" if len(got) < MIN_MODELS
                         else "holds across models" if all(v == "passes" for v in got.values())
                         else "contradicted in some model" if "fails" in got.values() else "not established")
    return out


def main(files):
    test = json.loads((BASE / "allocation.json").read_bytes())["test"]
    group, hops = [g for _, g in test], np.array([int(i[0]) for i, _ in test])
    ids_hash = hashlib.sha256(json.dumps([i for i, _ in test]).encode()).hexdigest()

    def read(paths):
        raw, bound = {}, set()
        for f in paths:
            for line in Path(f).read_text().splitlines():
                r = json.loads(line)
                key = (r["arch"], r["seed"], r["model"])
                assert key not in raw, "duplicate record"
                assert r["smoke"] is False and r["ids_hash"] == ids_hash, "smoke run or other questions"
                for k in ("iterative", "oneshot"):
                    if k in r:
                        assert len(r[k]) == len(test) and all(type(v) is int and 1 <= v <= 20 for v in r[k]), k
                bound.add((r["pin"], r["pair_hash"]))
                raw[key] = r
        assert len(bound) == 1, "records of different runs"
        return raw, bound.pop()

    old, old_bound = read(sorted((BASE / "results").glob("raw_*.jsonl")))
    new, new_bound = read(files)
    assert old_bound[1] == new_bound[1], "other fitting pairs than the baselines"
    hit = lambda rec, k: (np.array(rec[k]) <= hops).astype(float)
    per_arch, checks = {}, {}
    for a in ARCHS:
        def stack(raw, model, key):
            if not all((a, s, model) in raw for s in SEEDS):
                return None
            return np.stack([hit(raw[a, s, model], key) for s in SEEDS])

        x = dict(full=stack(old, "evidence", "iterative"), rank16_graft=stack(old, "rank16", "iterative"),
                 one_shot=stack(old, "question_only", "oneshot"), direct16=stack(new, "direct16", "iterative"),
                 direct16_own_one_shot=stack(new, "direct16", "oneshot"),
                 direct16_question=stack(new, "direct16_question", "iterative"),
                 question_one_shot=stack(new, "direct16_question", "oneshot"),
                 refit_one_shot=stack(new, "question_only", "oneshot"),
                 continued=stack(new, "continued", "iterative"))
        x = {k: v for k, v in x.items() if v is not None}
        if "direct16" not in x:
            continue
        per_arch[a] = analyze_arch(x, group)
        refit = stack(new, "question_only", "oneshot")
        if refit is not None:  # how close the one-shot selector refitted here is to the one of exp31
            checks[a] = dict(exact=float(refit.mean()), exp31=float(x["one_shot"].mean()),
                             same_ranks=float(np.mean([np.mean(np.array(new[a, s, "question_only"]["oneshot"])
                                                              == np.array(old[a, s, "question_only"]["oneshot"])) for s in SEEDS])))
    return dict(per_arch=per_arch, verdicts=verdicts(per_arch), one_shot_refit=checks,
                learning_rates={f"{a} {m}": new[a, s, m]["lr"] for a, s, m in new if m.startswith("direct")})


if __name__ == "__main__":
    text = json.dumps(main(sys.argv[1:]), indent=1)
    Path(sys.argv[1]).with_name("results.json").write_text(text + "\n", newline="\n")
    print(text)
