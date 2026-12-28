"""Registered analysis of raw.jsonl. Written before these models scored these questions. A reanalysis: the questions are not new."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS, MODELS, DRAWS = (0, 1, 2), ("question_only", "evidence", "rank2", "rank16"), 10000
MARGIN, LEVEL = 0.03, 97.5  # one decision per rank, two ranks: Bonferroni


def analyze(raw):
    _, group, source, linked = zip(*json.loads((HERE / "allocation.json").read_bytes())["test"])
    group, source, linked = np.array(group), np.array(source), np.array(linked, bool)
    everyone = np.ones(len(group), bool)

    def est(x, mask=everyone, level=LEVEL):
        """x: seeds x questions; linked groups are resampled after averaging seeds"""
        u, g = np.unique(group[mask], return_inverse=True)
        draw = np.random.default_rng(23).integers(0, len(u), (DRAWS, len(u)))
        b = np.bincount(g, x.mean(0)[mask], len(u))[draw].sum(1) / np.bincount(g, minlength=len(u))[draw].sum(1)
        a = (100 - level) / 2
        return dict(mean=float(x[:, mask].mean()), ci=np.percentile(b, [a, 100 - a]).tolist(), level=level,
                    by_seed=x[:, mask].mean(1).tolist(), n=int(mask.sum()), groups=len(u))

    def hit(m, mode="iterative", k=5):
        return np.array([np.array(raw[m, s][mode]) <= k for s in SEEDS], float)

    one = hit("question_only", "oneshot")  # the comparator of exp13
    full = hit("evidence")

    def gain_label(e):
        lo, hi = e["ci"]
        if lo > 0 and min(e["by_seed"]) > 0:
            return "shown"
        return "at most 3 points" if hi < MARGIN else "not shown"

    def retention_label(e):
        lo, hi = e["ci"]
        if lo > -MARGIN:
            return "within 3 points"
        if hi < -MARGIN:
            return "loses more than 3 points"
        return "loses, size uncertain" if hi < 0 else "inconclusive"

    def judged(x, label):
        e = est(x)
        e["decision"] = label(e)
        return e

    res = dict(n=len(group), groups=len(set(group.tolist())))
    res["gain_over_one_shot"] = {m: judged(x - one, gain_label) for m, x in (("full", full), ("rank16", hit("rank16")), ("rank2", hit("rank2")))}
    res["against_full"] = {r: judged(hit(r) - full, retention_label) for r in ("rank16", "rank2")}
    res["answer"] = {}
    for r in ("rank16", "rank2"):  # each rank on its own; all three conditions are needed, so they need no further correction
        yes = all(res["gain_over_one_shot"][m]["decision"] == "shown" for m in ("full", r)) and res["against_full"][r]["decision"] == "within 3 points"
        res["answer"][r] = "keeps the gain, within a 3-point tolerance" if yes else "not established"

    # Secondary and descriptive, 95%
    subsets = dict(all=everyone, linked_to_fitting=linked, not_linked=~linked, dev=source == "dev", train=source == "train")
    contrasts = dict(full_minus_one_shot=full - one, rank16_minus_one_shot=hit("rank16") - one, rank2_minus_one_shot=hit("rank2") - one,
                     rank16_minus_full=hit("rank16") - full, rank2_minus_full=hit("rank2") - full,
                     rank16_minus_control_iterative=hit("rank16") - hit("question_only"), rank2_minus_control_iterative=hit("rank2") - hit("question_only"))
    res["subsets"] = {s: {c: est(x, m, 95) for c, x in contrasts.items()} for s, m in subsets.items()}
    res["recall"] = {f"{m}_{mode}": {k: float(hit(m, mode, k).mean()) for k in range(4, 11)} for m in MODELS for mode in ("iterative", "oneshot")}
    # Sensitivity: each primary estimate without one of the five largest linked groups
    largest = np.argsort(-np.bincount(group), kind="stable")[:5]
    res["without_one_large_group"] = {int(g): {c: est(x, group != g) for c, x in contrasts.items() if "control" not in c} for g in largest}
    g = res["gain_over_one_shot"]["full"]
    res["share_of_gain_kept"] = {r: float((hit(r) - one).mean() / (full - one).mean()) for r in ("rank16", "rank2")} if g["ci"][0] > 0 else None
    return res


def load(path):
    """Refuse records that are incomplete, mixed between sessions of different code or data, or malformed"""
    records = [json.loads(x) for x in open(path, encoding="utf8")]
    raw = {(z["model"], z["seed"]): z for z in records}
    assert len(records) == len(raw) and set(raw) == {(m, s) for m in MODELS for s in SEEDS}, sorted(raw)
    assert len({z["manifest"] for z in records}) == 1
    allocation = hashlib.sha256((HERE / "allocation.json").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    n = len(json.loads((HERE / "allocation.json").read_bytes())["test"])
    for z in records:
        assert z["allocation"] == allocation
        for mode in ("iterative", "oneshot"):
            assert len(z[mode]) == n and all(type(v) is int and 4 <= v <= 20 for v in z[mode])
    return raw


if __name__ == "__main__":
    text = json.dumps(analyze(load(sys.argv[1])), indent=1)
    Path(sys.argv[1]).with_name("results.json").write_text(text + "\n", newline="\n")
    print(text)
