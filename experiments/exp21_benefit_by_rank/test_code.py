"""Synthetic checks: verdicts of the analysis, and the algebra of the grafts when torch is present."""
import json
from pathlib import Path

import numpy as np

from analyze import RANKS, SEEDS, analyze

a = json.loads((Path(__file__).resolve().parent / "allocation.json").read_bytes())
ids = [i for i, _ in a["test"]]
assert len(ids) == len(set(ids)) == 870 and not set(ids) & set(a["reserve"])
rng = np.random.default_rng(0)


def fake(level, random_level):
    raw = {}
    for s in SEEDS:
        u, v = rng.random(len(ids)), rng.random(len(ids))
        for m in ("question_only", "evidence", *(f"rank{r}" for r in RANKS), *(f"random{k}" for k in range(5)), "without_top2"):
            p = {"question_only": 0.36, "evidence": 0.78, "without_top2": 0.5}.get(m, random_level if m.startswith("random") else None)
            p = level[int(m[4:])] if p is None else p
            raw[m, s] = dict(correct=(u < p).astype(int).tolist(), empty=(v < 0.7).astype(int).tolist(), names=(v < 0.7).astype(int).tolist(),
                             iterative=np.where(u < p, 4, 9).tolist(), oneshot=np.where(v < 0.8, 4, 9).tolist())
    return analyze(raw)


def verdict(level, random_level):
    x = fake(level, random_level)
    return [(x["primary"][k]["decision"], x["primary"][k]["confirmatory"]) for k in ("rank2_deficit", "smaller_components", "benefit_at_16")], x


step = {r: 0.66 if r <= 2 else 0.77 for r in RANKS}
v, x = verdict(step, 0.66)
assert v[0] == v[1] == ("supported, above 3 points", True) and v[2][0].startswith("supported") and v[2][1] and x["smallest_rank_within_3_points"] == 4
v, _ = verdict(step, 0.77)  # any added change helps as much
assert v[1] == ("inconclusive", True) and not v[2][1]
v, x = verdict({r: 0.78 for r in RANKS}, 0.78)
assert v[0] == ("rejected as material", True) and not v[1][1] and not v[2][1]
v, _ = verdict({r: 0.765 for r in RANKS}, 0.765)  # a real but small deficit
assert v[0][0] == "supported, below 3 points" and v[1][0] == "rejected as material"
v, x = verdict({r: 0.55 if r <= 2 else 0.68 for r in RANKS}, 0.55)  # still repair: below the harmless level
assert v[1][0].startswith("supported") and not v[2][0].startswith("supported") and v[2][1]
assert fake({r: 0.5 for r in RANKS}, 0.5)["recall_recovery_rank2"]["decision"] == "rejected"
print("analysis checks passed")
try:
    import torch
except ImportError:
    torch = None
if torch:
    import os

    os.environ.setdefault("A1_DIR", ".")
    from score import variants

    q = {"w": torch.randn(90, 80), "small": torch.randn(2, 80), "bias": torch.randn(80)}
    e = {k: v + torch.randn_like(v) for k, v in q.items()}
    V = dict(variants(q, e, 0))
    d = {k: {n: v[n] - q[n] for n in q} for k, v in V.items()}
    for r in RANKS:
        assert torch.linalg.matrix_rank(d[f"rank{r}"]["w"], atol=1e-3) == r
    assert torch.allclose(d["rank2"]["w"] + d["without_top2"]["w"], d["evidence"]["w"], atol=1e-4)
    sv = torch.linalg.svdvals
    extra = [d[f"random{k}"]["w"] - d["rank2"]["w"] for k in range(5)]
    for x in extra:  # same spectrum as components 3 to 16, and orthogonal to the first two
        assert torch.allclose(sv(d["rank16"]["w"])[:16], sv(d["rank2"]["w"] + x)[:16], rtol=1e-3)
        assert (d["rank2"]["w"].T @ x).abs().max() < 1e-2 and (d["rank2"]["w"] @ x.T).abs().max() < 1e-2
    assert not torch.allclose(extra[0], extra[1])
    assert all(torch.equal(V[k][n], e[n]) or torch.allclose(V[k][n], e[n], atol=1e-6) for k in V if k != "question_only" for n in ("small", "bias"))
    print("graft checks passed")
