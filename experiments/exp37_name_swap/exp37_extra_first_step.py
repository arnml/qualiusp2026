"""Added analysis of exp37 (not a registered mark): the injection contrast of the iterative selector minus the same contrast
at its first step, and the first step's picks against exp26's. Reads the saved files only; numpy.

    python exp37_extra_first_step.py RUN_FOLDER REPO/experiments
"""

import json
import sys
from pathlib import Path

import numpy as np

SEED, DRAWS, FLIPS = 37, 10_000, 100_000


def interval(d, g):
    u, g = np.unique(g, return_inverse=True)
    s, n = np.bincount(g, d, len(u)), np.bincount(g, minlength=len(u))
    rng, out = np.random.default_rng(SEED), []
    for at in range(0, DRAWS, 1000):
        pick = rng.integers(0, len(u), (min(1000, DRAWS - at), len(u)))
        out.append(s[pick].sum(1) / n[pick].sum(1))
    return [float(v) for v in np.percentile(np.concatenate(out), [2.5, 97.5])]


def sign_flip(d, g):
    _, g = np.unique(g, return_inverse=True)
    s = np.bincount(g, d)
    seen, rng, count = abs(s.sum()), np.random.default_rng(SEED), 0
    for _ in range(FLIPS // 5000):
        count += int((np.abs((rng.integers(0, 2, (5000, len(s))) * 2.0 - 1) @ s) >= seen - 1e-9).sum())
    return (1 + count) / (1 + FLIPS)


def main(folder, experiments):
    folder, experiments = Path(folder), Path(experiments)
    record = json.loads((folder / "allocation.json").read_bytes())
    raw = [json.loads(v) for v in (folder / "raw.jsonl").read_text().splitlines()]
    runs = sorted((z for z in raw if z["model"] == "iterative"), key=lambda z: z["seed"])
    assert runs, "no iterative run in raw.jsonl"
    at = [i for i, r in enumerate(record) if "dropped" not in r]

    def contrast(field):
        exact = lambda c: np.array([[set(z[field][c][i]) == set(record[i]["chain"]) for i in at] for z in runs], float)
        return (exact("inject_control") - exact("inject_bridge")).mean(0)

    later, first = contrast("picks"), contrast("first_step")
    out = dict(seeds=[z["seed"] for z in runs], questions=len(at))
    for key in ("group", "whole_file_group"):
        g = np.array([record[i][key] for i in at])
        out[key] = {name: dict(mean=float(d.mean()), ci=interval(d, g), p=sign_flip(d, g))
                    for name, d in (("iterative", later), ("first_step", first), ("iterative_minus_first_step", later - first))}

    ids = [i for i, _ in json.loads((experiments / "exp25_oracle_bridge/results/allocation.json").read_bytes())]
    old = {z["seed"]: z["picks"]["e_only_1pass"] for z in
           map(json.loads, (experiments / "exp26_answer_control/results/raw.jsonl").read_text().splitlines())}
    place = {r["id"]: i for i, r in enumerate(record)}
    out["first_step_other_set_than_exp26"] = {}
    for z in runs:
        pairs = [(z["first_step"]["original"][place[i]], v) for i, v in zip(ids, old[z["seed"]], strict=True) if i in place]
        out["first_step_other_set_than_exp26"][f"s{z['seed']}"] = (
            dict(questions=len(pairs), share=float(np.mean([set(a) != set(b) for a, b in pairs]))) if pairs else None)
    (folder / "extra_first_step.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main(*sys.argv[1:3])
