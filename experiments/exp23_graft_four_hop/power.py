"""What was known before registration: exp13 re-read with linked groups, and the power of this design.

    python power.py        (uses exp13 per-question hits and, for the graft against the full model, exp21 outcomes on 2-3 hops)
"""
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
N = NormalDist()
Z = N.inv_cdf(1 - 0.025 / 2)  # 97.5% two-sided


def main():
    rows = json.loads((HERE / "allocation.json").read_bytes())["test"]
    group = np.array([g for _, g, _, _ in rows])
    linked = np.array([l for *_, l in rows], bool)
    h = json.loads((EXP / "exp13_cascade/results/hits_compact.json").read_bytes())

    def bits(k):
        n, x = h[k].split(":")
        return [int(c) for c in bin(int(x, 16))[2:].zfill(len(x) * 4)[: int(n)]]

    def hits(model):
        return np.array([bits(f"f4_dev|{model}{s}|hit5") + bits(f"f4_train|{model}{s}|hit5") for s in ("", "_s1", "_s2")], float)

    def boot(x, mask):
        u, g = np.unique(group[mask], return_inverse=True)
        d = np.random.default_rng(23).integers(0, len(u), (10000, len(u)))
        b = np.bincount(g, x[mask], len(u))[d].sum(1) / np.bincount(g, minlength=len(u))[d].sum(1)
        return 100 * x[mask].mean(), 100 * b.std(), (100 * np.percentile(b, [2.5, 97.5])).round(1).tolist()

    diff = hits("iter_iter") - hits("ctrl_oneshot")
    print("exp13 iterative minus one-shot, recall@5 points, resampling linked groups")
    for name, x in (("seed 0", diff[0]), ("mean of 3 seeds", diff.mean(0))):
        for sub, m in (("all 566", group >= 0), ("linked to fitting", linked), ("not linked", ~linked)):
            mean, se, ci = boot(x, m)
            print(f"  {name}, {sub} (n={m.sum()}): {mean:+.1f} {ci} SE {se:.1f}")
    mean, se, _ = boot(diff.mean(0), group >= 0)
    deff = se / (100 * diff.mean(0).std() / len(rows) ** 0.5)
    print(f"gain over one-shot: SE {se:.1f}; detectable at 80% power {(Z + N.inv_cdf(.8)) * se:.1f}; power for a gain of 4 points {N.cdf(4 / se - Z):.0%}, of 10 points {N.cdf(10 / se - Z):.0%}")
    print(f"design effect of the groups on the SE: {deff:.2f}")
    # Graft against full: per-question SD of the 3-seed difference on 2-3 hops (exp21), enlarged for four hops
    raw = {(z["model"], z["seed"]): (np.array(z["iterative"]) <= 5).astype(float)
           for z in map(json.loads, open(EXP / "exp21_benefit_by_rank/results/raw.jsonl")) if "iterative" in z}
    print("These are scenarios, not estimates: the spread on four hops and the effect of the groups on this contrast are unknown")
    for rank in (2, 16):
        sd = np.mean([raw[f"rank{rank}", s] - raw["evidence", s] for s in range(3)], 0).std()
        for spread, design in ((1.0, 1.0), (1.3, deff), (2.0, 2.5)):
            se = 100 * spread * sd / len(rows) ** 0.5 * design
            print(f"rank {rank} minus full, spread x{spread}, groups x{design:.2f}: SE {se:.1f}; power to read 'within 3 points' if equal {N.cdf(3 / se - Z):.0%}, if 1 point lower {N.cdf(2 / se - Z):.0%}")


if __name__ == "__main__":
    main()
