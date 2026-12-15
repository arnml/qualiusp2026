"""Registered paired analysis, no model or private text required."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = ("control", "graft", "full")
CONDITIONS = ("correct", "same", "other", "shuffled", "empty", "greedy")
N = 491


def analyze(data):
    assert set(data["hits"]) == set(MODELS)
    rng = np.random.default_rng(18)
    draws = rng.integers(0, N, (10000, N))
    estimates = {}

    def contrast(name, x):
        reps = x[draws].mean(1)
        ci = np.percentile(reps, [2.5,97.5])
        values, counts = np.unique(x, return_counts=True)
        estimates[name] = dict(mean=float(x.mean()), ci=ci.tolist(), bootstrap_nonpositive=int((reps<=0).sum()),
                               counts={str(int(v)): int(c) for v,c in zip(values,counts)})
        return ci

    scores, sensitivity = {}, {}
    for m in MODELS:
        raw = bytes.fromhex(data["hits"][m])
        bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8)).astype(int)
        assert len(bits) == 8*((6*N+7)//8) and not bits[6*N:].any()
        rows = bits[:6*N].reshape(6,N)
        scores[m] = dict(zip(CONDITIONS,rows.sum(1).tolist()))
        sensitivity[m] = rows[0]-rows[1]
        contrast(m, sensitivity[m])
        for i in (2,3,4):
            contrast(m+"-"+CONDITIONS[i], rows[0]-rows[i])
    low, high = contrast("interaction",sensitivity["graft"]-sensitivity["control"])
    lo, hi = estimates["graft"]["ci"]
    diff = contrast("preservation",sensitivity["graft"]-sensitivity["full"])
    verdict = "passes" if min(low,lo)>0 else "contrary" if min(high,hi)<=0 else "inconclusive"
    gate = verdict=="passes" and estimates["full"]["ci"][0]>0
    preservation = ("passes" if diff[0]>-.03 else "unresolved") if gate else "not gated in"
    return dict(n=N,scores=scores,contrasts=estimates,primary=verdict,preservation=preservation)


if __name__ == "__main__":
    print(json.dumps(analyze(json.loads((HERE/"results/hits.json").read_bytes())),indent=2))
