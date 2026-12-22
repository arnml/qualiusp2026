"""Checks on synthetic outcomes: known lexical, first-name and relation-using scorers must get the right decision."""
import json
from pathlib import Path

import numpy as np
from analyze import analyze
from roles import build

n = len(json.loads((Path(__file__).with_name("allocation.json")).read_bytes())["test"])
rng = np.random.default_rng(0)
N = len(build())
relation = np.tile([1, 1, -1, -1, 1, -1, 0], (N, 1)).astype(float)
words = np.tile([1, 1, 1, 1, 1, -1, 0], (N, 1)).astype(float) * np.r_[[1] * 4, 1, 1, 0]
first = np.tile([1, -1, -1, 1, 1, -1, 0], (N, 1)).astype(float)


def raw(roles, p_evidence, p_mismatched):
    out = {}
    for s in range(3):
        for m in ("question_only", "evidence", "mismatched", "rank2", "vectors_only"):
            p = {"evidence": p_evidence, "rank2": p_evidence, "mismatched": p_mismatched}.get(m, .4)
            hit = lambda q: (rng.random(n) < q).astype(int).tolist()  # noqa: E731
            worst = lambda q: np.where(rng.random(n) < q, 3, 9).tolist()  # noqa: E731
            out[m, s] = dict(final_correct=hit(p), final_empty=hit(.6), final_names=hit(.6), iterative=worst(p), oneshot=worst(.7), roles=roles.tolist())
    out["hotpot_start", 0] = out["question_only", 0]
    return out


for roles, want in ((relation, "supported"), (words, "rejected"), (first, "rejected")):
    assert analyze(raw(roles, .8, .65))["primary"]["relation"]["decision"] == want
assert analyze(raw(words, .8, .65))["primary"]["content"]["decision"] == "supported"
assert analyze(raw(words, .7, .7))["primary"]["content"]["decision"] in ("rejected", "inconclusive")
print("synthetic checks passed")
