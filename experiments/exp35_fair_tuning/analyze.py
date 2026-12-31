"""PROTOCOL.md: uv run python analyze.py results/raw_*.jsonl (writes results.json next to the first file)."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARCHS = ("hotpot_minilm6", "minilm6", "minilm12", "tinybert")
ARMS = ("direct16", "continued")
LEAD = 0.015


def interval(diff, groups, rng):
    """95% percentile bootstrap of the mean over linked groups."""
    ids = {g: i for i, g in enumerate(sorted(set(groups)))}
    at = np.array([ids[g] for g in groups])
    total, size = np.bincount(at, diff), np.bincount(at)
    draws = rng.integers(0, len(ids), (10000, len(ids)))
    means = total[draws].sum(1) / size[draws].sum(1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def analyze(records, groups):
    """records: the raw lines. A model without all seeds of both arms is not run."""
    rng = np.random.default_rng(35)
    got = {(r["arch"], r["model"], r["seed"]): r for r in records}
    assert len(got) == len(records) and len({(r["pin"], r["pair_hash"], r["held_hash"]) for r in records}) <= 1
    out = {}
    for a in ARCHS:
        if not all((a, m, s) in got for m in ARMS for s in range(3)):
            out[a] = dict(status="not run")
            continue
        per = {m: np.array([np.array(got[a, m, s]["iterative"]) <= 2 for s in range(3)], float) for m in ARMS}
        diff = (per["direct16"] - per["continued"]).mean(0)
        lead = float(diff.mean())
        out[a] = dict(
            status="keeps the lead" if lead >= LEAD else "below the mark", lead=lead, ci=interval(diff, groups, rng),
            by_seed=[float(v) for v in (per["direct16"] - per["continued"]).mean(1)],
            exact={m: float(per[m].mean()) for m in ARMS}, rates={m: got[a, m, 0]["lr"] for m in ARMS})
        assert all(len({got[a, m, s]["lr"] for s in range(3)}) == 1 for m in ARMS), "a rate differs between seeds"
        if all((a, "recipe", s) in got for s in range(3)):
            recipe = np.mean([np.array(got[a, "recipe", s]["iterative"]) <= 2 for s in range(3)], 0)
            out[a]["lead_over_recipe_rate"] = float((per["direct16"].mean(0) - recipe).mean())
    count = lambda s: sum(v["status"] == s for v in out.values())
    out["verdict"] = ("pass" if count("keeps the lead") >= 3 else
                      "fail" if count("below the mark") >= 2 else "not established")
    return out


def main(files):
    held = json.loads((HERE / "heldout.json").read_bytes())["heldout"]
    records = [json.loads(Path(f).read_text(encoding="utf8")) for f in files]
    ids_hash = hashlib.sha256(json.dumps([i for i, _ in held]).encode()).hexdigest()
    assert all(r["held_hash"] == ids_hash for r in records), "not the held-out questions of heldout.json"
    assert not any(r["smoke"] for r in records) and all(len(r["iterative"]) == len(held) for r in records)
    out = analyze(records, [g for _, g in held])
    (Path(files[0]).parent / "results.json").write_text(json.dumps(out, indent=1) + "\n", newline="\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
