"""Read only complete exp29 runs and compute paired linked-group intervals."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from design import ARMS, CONDITIONS, RANKS, SEEDS, SPLIT, split_hash


def decision(contrasts):
    correct = contrasts["correct"]
    guards = [contrasts[key]["ci"][0] for key in ("empty", "wrong")]
    if (correct["mean"] >= 0.03 and correct["ci"][0] > 0 and min(correct["by_seed"]) > 0
            and min(guards) > -0.03):
        return "advance"
    if correct["ci"][1] < 0.03 or any(contrasts[k]["ci"][1] < -0.03 for k in ("empty", "wrong")):
        return "stop"
    return "inconclusive"


def analyze(raw, split):
    hops = np.array([int(qid[0]) for qid in split["evaluation"]])
    _, group = np.unique(split["groups"], return_inverse=True)
    sizes = np.bincount(group)
    draws = np.random.default_rng(29).integers(0, len(sizes), (10000, len(sizes)))
    denominators = sizes[draws].sum(axis=1)

    def estimate(values):
        sums = np.bincount(group, weights=values.mean(axis=0))
        boot = sums[draws].sum(axis=1) / denominators
        return dict(mean=float(values.mean()), ci=np.percentile(boot, [2.5, 97.5]).tolist(),
                    by_seed=values.mean(axis=1).tolist(),
                    by_hop={str(h): float(values[:, hops == h].mean()) for h in (2, 3)})

    results = dict(group_sizes=dict(Counter(sizes.tolist())), accuracy={}, contrasts={})
    for name, hits in raw.items():
        results["accuracy"][name] = {c: estimate(hits[c]) for c in CONDITIONS}
    for rank in RANKS:
        comparisons = {}
        current = raw[f"functional_{rank}"]
        controls = [f"{arm}_{rank}" for arm in ("svd", "correct_only", "random")]
        if rank == 2:
            controls.append("matched_2")
        for name in controls:
            diff = {c: current[c] - raw[name][c] for c in CONDITIONS}
            comparisons[name] = {c: dict(**estimate(values), discordance=float((values != 0).mean()))
                                 for c, values in diff.items()}
        svd = raw[f"svd_{rank}"]["correct"]
        comparisons["full_minus_svd"] = estimate(raw["evidence"]["correct"] - svd)
        comparisons["benefit"] = estimate(current["correct"] - raw["question"]["empty"])
        for c in ("empty", "wrong"):
            comparisons[f"interaction_{c}"] = estimate(current["correct"] - svd - current[c] + raw[f"svd_{rank}"][c])
        results["contrasts"][str(rank)] = comparisons

    primary = results["contrasts"]["2"]
    results["decision"] = decision(primary["svd_2"])
    results["positive_interactions"] = all(primary[f"interaction_{c}"]["ci"][0] > 0 for c in ("empty", "wrong"))
    bounds = [primary["correct_only_2"][c]["ci"][0] for c in CONDITIONS]
    results["retain_penalties"] = max(bounds) > 0 and min(bounds) > -0.03
    return results


def read(folder):
    manifest = json.loads((folder / "run.json").read_bytes())
    assert manifest["split"] == split_hash()
    split = json.loads(SPLIT.read_bytes())
    arms = [f"{arm}_{r}" for arm in ARMS for r in RANKS] + ["matched_2", "question", "evidence"]
    raw = {}
    for arm in arms:
        hits = []
        for seed in SEEDS:
            row = json.loads((folder / f"{seed}_{arm}.json").read_bytes())
            assert row["run"] == manifest and row["seed"] == seed and row["arm"] == arm
            hits.append(row["hits"])
        raw[arm] = {}
        for c in CONDITIONS:
            values = np.array([r[c] for r in hits], dtype=float)
            assert values.shape == (len(SEEDS), len(split["evaluation"]))
            assert np.isin(values, [0, 1]).all()
            raw[arm][c] = values
    return analyze(raw, split)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    results = read(folder)
    (folder / "results.json").write_text(json.dumps(results, indent=1, allow_nan=False) + "\n", newline="\n")
    print("Rank 2 versus SVD", results["contrasts"]["2"]["svd_2"])
    print("Decision", results["decision"])
