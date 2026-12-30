"""Registered analysis of the raw files of both kernels. Written before any score.

uv run python analyze.py results/raw_*.jsonl
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARCHS = ("hotpot_minilm6", "minilm6", "minilm12", "tinybert", "electra")
SEEDS, DRAWS, K = (0, 1, 2), 10000, 5
MARGIN = 0.03
TESTS = ("rank16_keeps", "rank16_adds", "rank2_loses", "rank2_still_gains", "iteration_needed")
MIN_GATED = 3


def analyze_arch(raw, group, hops):
    """raw[seed][model] is a record; group and hops are per question."""
    group, hops = np.asarray(group), np.asarray(hops)
    n_groups = group.max() + 1
    draws = np.random.default_rng(31).integers(0, n_groups, (DRAWS, n_groups))
    size = np.bincount(group, minlength=n_groups)[draws].sum(1)

    def boot(x):
        """x: one value per question"""
        return np.bincount(group, x, n_groups)[draws].sum(1) / size

    def get(model, key):
        return np.array([raw[s][model][key] for s in SEEDS], float)

    def ci(b):
        return np.percentile(b, [2.5, 97.5]).tolist()

    def diff(x):
        """x: seeds x questions"""
        return dict(mean=float(x.mean()), ci=ci(boot(x.mean(0))), by_seed=x.mean(1).tolist())

    models = ("question_only", "evidence", "rank2", "rank16", "random_tail")
    exact = {m: (get(m, "iterative") <= hops).astype(float) for m in models}  # the k supports are the first k
    recall = {m: (get(m, "iterative") <= K).astype(float) for m in models}
    one = (get("question_only", "oneshot") <= hops).astype(float)  # the control run the way it was trained
    own = {m: (get(m, "oneshot") <= hops).astype(float) for m in models}  # each variant with no earlier passage
    full, r2, r16 = exact["evidence"], exact["rank2"], exact["rank16"]

    def status(passes, fails):
        return "passes" if passes else "fails" if fails else "inconclusive"

    def test(x, passes, fails):
        e = diff(x)
        e["status"] = status(passes(e), fails(e))
        return e

    gain = test(full - one, lambda e: e["ci"][0] > MARGIN, lambda e: e["ci"][1] < MARGIN)
    t = dict(
        rank16_keeps=test(r16 - full, lambda e: e["ci"][0] > -MARGIN, lambda e: e["ci"][1] < -MARGIN),
        rank16_adds=None,
        rank2_loses=test(r2 - full, lambda e: e["ci"][1] < -MARGIN, lambda e: e["ci"][0] > -MARGIN),
        rank2_still_gains=test(r2 - one, lambda e: e["ci"][0] > 0, lambda e: e["ci"][1] <= 0),
        iteration_needed=test(full - own["evidence"], lambda e: e["ci"][0] > 0, lambda e: e["ci"][1] <= 0),
    )
    more, tail = diff(r16 - r2), diff(r16 - exact["random_tail"])  # components 3 to 16 count only if both hold
    t["rank16_adds"] = dict(over_rank2=more, over_random_tail=tail, status=status(
        more["ci"][0] > 0 and tail["ci"][0] > 0, more["ci"][1] <= 0 or tail["ci"][1] <= 0))

    def share(m):
        """Share of the full model's gain over one-shot that the variant keeps (ratio of mean differences)."""
        num, den = (exact[m] - one).mean(0), (full - one).mean(0)
        a, b = boot(num), boot(den)
        return dict(mean=float(num.mean() / den.mean()), ci=ci(a / b)) if (b > 0).all() else None

    return dict(
        gain=gain,
        tests=t,
        # Descriptive
        exact={m: float(exact[m].mean()) for m in models},
        one_shot_exact=float(one.mean()),
        own_one_shot_exact={m: float(own[m].mean()) for m in models},
        iterative_over_own_one_shot={m: diff(exact[m] - own[m]) for m in models},
        recall5={m: float(recall[m].mean()) for m in models},
        kept={m: share(m) for m in ("rank2", "rank16", "random_tail", "question_only")},
        by_hops={int(h): {m: float((exact[m] - one)[:, hops == h].mean()) for m in models} for h in np.unique(hops)},
    )


def verdicts(per_arch):
    """The gate of a model is its own gain. A claim holds across models only if it passes in every gated model and
    enough of them are gated."""
    gated = [a for a, r in per_arch.items() if r["gain"]["status"] == "passes"]
    out = dict(gain={a: r["gain"]["status"] for a, r in per_arch.items()}, gated=gated)
    for name in TESTS:
        got = {a: per_arch[a]["tests"][name]["status"] for a in gated}
        out[name] = dict(by_model=got, verdict="not testable" if len(gated) < MIN_GATED
                         else "holds across models" if all(v == "passes" for v in got.values())
                         else "contradicted in some model" if "fails" in got.values() else "not established")
    return out


def main(files):
    test = json.loads((HERE / "allocation.json").read_bytes())["test"]
    group, hops = [g for _, g in test], [int(i[0]) for i, _ in test]
    raw, bound = {}, set()
    ids_hash = hashlib.sha256(json.dumps([i for i, _ in test]).encode()).hexdigest()
    for f in files:
        for line in Path(f).read_text().splitlines():
            r = json.loads(line)
            slot = raw.setdefault(r["arch"], {}).setdefault(r["seed"], {})
            assert r["model"] not in slot, "duplicate record"
            assert r["smoke"] is False and r["ids_hash"] == ids_hash, "smoke run or other questions"
            for key in ("iterative", "oneshot"):
                assert len(r[key]) == len(test) and all(type(v) is int and 1 <= v <= 20 for v in r[key]), key
            bound.add((r["pin"], r["pair_hash"]))
            slot[r["model"]] = r
    assert len(bound) == 1, "records of different runs"
    assert set(raw) == set(ARCHS) and all(set(v) == set(SEEDS) and all(set(m) == {"question_only", "evidence", "rank2", "rank16", "random_tail"} for m in v.values()) for v in raw.values())
    per_arch = {a: analyze_arch(raw[a], group, hops) for a in ARCHS}
    return dict(per_arch=per_arch, verdicts=verdicts(per_arch))


if __name__ == "__main__":
    text = json.dumps(main(sys.argv[1:]), indent=1)
    Path(sys.argv[1]).with_name("results.json").write_text(text + "\n", newline="\n")
    print(text)
