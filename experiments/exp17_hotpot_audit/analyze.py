"""Reproduce exp16 sensitivity or evaluate exp17 compact question hits."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "exp16_rank2_replication"


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def unpack(value, size):
    n, bits = value.split(":")
    raw = bin(int("1" + bits, 16))[3:]
    assert int(n) == size and len(raw) == 4 * ((size + 3) // 4) and "1" not in raw[size:]
    return np.array(list(raw[:size]), dtype=int)


def summarize(hits, split, mask):
    def values(name):
        return unpack(hits[split + "|" + name], len(mask))[mask]

    b, g, t = map(values, ("ctrl_iter", "g_r2", "iter_iter"))
    n = len(b)
    gap = t - b
    gain = g - b
    draws = np.random.default_rng(17).integers(0, n, (5000, n))
    den = gap[draws].sum(axis=1)
    ratios = np.divide(gain[draws].sum(axis=1), den, out=np.zeros(5000), where=den > 0)

    def ci(x):
        return np.percentile(x, [2.5, 97.5]).tolist()

    result = dict(n=n, control=int(b.sum()), graft=int(g.sum()), full=int(t.sum()),
                  absolute_gain=float(gain.mean()), gap=float(gap.mean()), gap_ci=ci(den / n), recovery_ci=ci(ratios),
                  nonpositive=int((den <= 0).sum()))
    for name, key in [("g_r2", "recovery"), ("g_rand_r2", "random"), ("g_noise_r2", "noise")]:
        if split + "|" + name in hits:
            result[key] = float((values(name) - b).sum() / gap.sum()) if gap.sum() > 0 else None
    if split + "|ctrl_oneshot" in hits:
        result["one_shot"] = int(values("ctrl_oneshot").sum())
    return result


def sensitivity():
    ids = load(PREV / "split_ids.json")
    pool = set(load(HERE / "pool_ids.json"))
    hits = load(PREV / "results/hits_compact.json")
    output = {}
    for split in ("hp_tune", "hp_test"):
        mask = np.array([x in pool for x in ids[split]])
        output[split] = {k: summarize(hits, split, m) for k, m in
                         [("all", np.ones_like(mask)), ("pool", mask), ("outside", ~mask)]}
    return output


def evaluate(hits):
    ids = load(HERE / "split_ids.json")
    tune, test = [summarize(hits, k, np.ones(len(ids[k]), dtype=bool)) for k in ("hp_tune", "hp_test")]
    if tune["gap"] < .05 or test["gap_ci"][0] <= 0:
        verdict = "not testable"
    elif tune["recovery"] <= 0 or max(tune["random"], tune["noise"]) >= tune["recovery"] / 2 or test["recovery"] < .8:
        verdict = "fails"
    elif test["recovery_ci"][0] <= .5:
        verdict = "inconclusive"
    else:
        verdict = "passes"
    return dict(tune=tune, test=test, verdict=verdict)


if __name__ == "__main__":
    print(json.dumps(evaluate(load(Path(sys.argv[1]))) if len(sys.argv) > 1 else sensitivity(), indent=2))
