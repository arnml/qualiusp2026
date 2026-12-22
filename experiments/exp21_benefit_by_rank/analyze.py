"""Registered analysis of raw.jsonl. Written before any score on these questions."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS, RANKS, DRAWS, MARGIN = (0, 1, 2), (1, 2, 4, 8, 16, 32, 64), 10000, 0.03
N_RANDOM = 5
N_MODELS = 10 + N_RANDOM


def analyze(raw):
    ids, group = zip(*json.loads((HERE / "allocation.json").read_bytes())["test"])
    group, hops = np.array(group), np.array([int(i[0]) for i in ids])
    G = group.max() + 1
    draw = np.random.default_rng(21).integers(0, G, (DRAWS, G))
    size = np.bincount(group, minlength=G)[draw].sum(1)

    def boot(x):
        return np.bincount(group, x, G)[draw].sum(1) / size

    def get(m, key):
        return np.array([raw[m, s][key] for s in SEEDS], float)

    def est(x, level=95):
        """x: seeds x questions"""
        a = (100 - level) / 2
        return dict(mean=float(x.mean()), ci=np.percentile(boot(x.mean(0)), [a, 100 - a]).tolist(), level=level, by_seed=x.mean(1).tolist())

    acc = {m: get(m, "correct") for m in ("question_only", "evidence", *(f"rank{r}" for r in RANKS), "without_top2")}
    empty, names = {m: get(m, "empty") for m in acc}, {m: get(m, "names") for m in acc}
    for store, key in ((acc, "correct"), (empty, "empty"), (names, "names")):  # the five draws are averaged
        store["random"] = np.mean([get(f"random{k}", key) for k in range(N_RANDOM)], 0)
    res_random = [float((acc["rank16"] - get(f"random{k}", "correct")).mean()) for k in range(N_RANDOM)]
    harmless = empty["question_only"]  # what the control reaches when it is given no earlier passage
    res = dict(n=len(ids), groups=int(G), rank16_minus_each_random_draw=res_random)

    def size_label(e, sign):
        """Exclusive categories for an expected sign and a margin of 3 points"""
        lo, hi = sorted(sign * v for v in e["ci"])
        if lo > 0 and min(sign * v for v in e["by_seed"]) > 0:
            return "supported, above 3 points" if lo > MARGIN else "supported, below 3 points" if hi < MARGIN else "supported, size uncertain"
        return "rejected as material" if hi < MARGIN else "inconclusive"

    # Fixed sequence at 95%: test 2 is confirmatory only if test 1 is supported, test 3 only if both are
    t1 = est(acc["rank2"] - acc["evidence"])
    t1["decision"] = size_label(t1, -1)
    a, b = est(acc["rank16"] - acc["rank2"]), est(acc["rank16"] - acc["random"])
    t2 = dict(over_rank2=a, over_random=b, decision=size_label(a, 1))
    if t2["decision"].startswith("supported") and b["ci"][0] <= 0:
        t2["decision"] = "inconclusive"  # an arbitrary change of the same size may do as well
    t3 = est(acc["rank16"] - harmless)
    t3["decision"] = size_label(t3, 1)
    open_ = True
    for t in (t1, t2, t3):
        t["confirmatory"] = open_
        open_ = open_ and t["decision"].startswith("supported")
    res["primary"] = dict(rank2_deficit=t1, smaller_components=t2, benefit_at_16=t3)

    def recovery(x):
        """Share of the change from the control to the full model, both measured in the same condition"""
        num, den = x["graft"] - x["control"], x["full"] - x["control"]
        b = boot(den.mean(0))
        s = np.where(b > 0, boot(num.mean(0)) / np.where(b > 0, b, 1), 0)
        return dict(share=float(num.mean() / den.mean()), ci=np.percentile(s, [2.5, 97.5]).tolist(), by_seed=(num.mean(1) / den.mean(1)).tolist()), s

    hit = {m: (get(m, "iterative") <= 5).astype(float) for m in ("question_only", "evidence", "rank1", "rank2", "rank4", "rank8", "rank16")}
    one = (get("question_only", "oneshot") <= 5).astype(float)
    # Secondary. Compactness on reserved questions, as announced in the qualification text
    c, sr = recovery(dict(graft=hit["rank2"], control=hit["question_only"], full=hit["evidence"]))
    c["decision"] = "rejected" if c["ci"][1] < 0.8 else "at least 80%" if c["ci"][0] >= 0.8 else "inconclusive"
    res["recall_recovery_rank2"] = c
    e, se = recovery(dict(graft=acc["rank2"], control=acc["question_only"], full=acc["evidence"]))
    e["recall_minus_accuracy_recovery_ci"] = np.percentile(sr - se, [2.5, 97.5]).tolist()
    res["accuracy_recovery_rank2"] = e

    # Descriptive curve
    res["curve"] = {m: dict(accuracy=float(acc[m].mean()), no_prefix=float(empty[m].mean()), names=float(names[m].mean()),
                            over_harmless=est(acc[m] - harmless), over_own_no_prefix=est(acc[m] - empty[m]), below_full=est(acc[m] - acc["evidence"]),
                            by_hops={int(h): float((acc[m] - harmless)[:, hops == h].mean()) for h in (2, 3)},
                            recall5=float(hit[m].mean()) if m in hit else None, recall5_over_one_shot=est(hit[m] - one) if m in hit else None) for m in acc}
    near = [res["curve"][f"rank{r}"]["below_full"]["ci"][0] > -MARGIN for r in RANKS]
    res["smallest_rank_within_3_points"] = next((r for i, r in enumerate(RANKS) if all(near[i:])), None)
    return res


if __name__ == "__main__":
    raw = {(z["model"], z["seed"]): z for z in map(json.loads, open(sys.argv[1]))}
    assert len(raw) == N_MODELS * len(SEEDS), len(raw)
    text = json.dumps(analyze(raw), indent=1)
    Path(sys.argv[1]).with_name("results.json").write_text(text + "\n", newline="\n")
    print(text)
