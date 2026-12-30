"""Checks of analyze.py, the allocation and the grafts (no model; the grafts need torch)."""
import json

import numpy as np

import analyze as a

N = 300
group = [i // 3 for i in range(N)]
hops = [2 + (i % 5 == 0) for i in range(N)]


def records(exact, one_shot):
    """exact[m] is the share of questions, the first ones of each hundred, whose k picks are the k supports."""
    worst = lambda share: [h if i % 100 < round(100 * share) else 20 for i, h in enumerate(hops)]
    out = {m: dict(iterative=worst(v)) for m, v in exact.items()}
    for m in out:
        out[m]["oneshot"] = worst(one_shot)
    return out


def arch(full=0.72, rank2=0.60, rank16=0.72, tail=0.60, one_shot=0.45):
    exact = dict(question_only=0.3, evidence=full, rank2=rank2, rank16=rank16, random_tail=tail)
    return a.analyze_arch({s: records(exact, one_shot) for s in a.SEEDS}, group, hops)


good = arch()
assert good["gain"]["status"] == "passes" and all(t["status"] == "passes" for t in good["tests"].values()), good["tests"]
assert np.isclose(good["kept"]["rank2"]["mean"], 0.15 / 0.27) and np.isclose(good["kept"]["rank16"]["mean"], 1.0)
enough = arch(rank2=0.72)
assert enough["tests"]["rank2_loses"]["status"] == "fails" and enough["tests"]["rank16_adds"]["status"] == "fails"
assert arch(one_shot=0.72)["gain"]["status"] == "fails"

v = a.verdicts(dict.fromkeys(a.ARCHS, good))
assert all(v[t]["verdict"] == "holds across models" for t in a.TESTS)
v = a.verdicts(dict(dict.fromkeys(a.ARCHS, good), electra=enough))
assert v["rank2_loses"]["verdict"] == "contradicted in some model" and v["rank16_keeps"]["verdict"] == "holds across models"
flat = dict.fromkeys(a.ARCHS, arch(one_shot=0.72))
assert a.verdicts(flat)["rank16_keeps"]["verdict"] == "not testable"

test = json.loads((a.HERE / "allocation.json").read_bytes())["test"]
assert len(test) == 718 == len({i for i, _ in test})
old = {i for i, _ in json.loads((a.HERE.parent / "exp21_benefit_by_rank/allocation.json").read_bytes())["test"]}
assert not old & {i for i, _ in test}

try:
    import torch
except ModuleNotFoundError:
    print("ok (grafts not checked: no torch)")
    raise SystemExit
import exp31_kaggle as k  # noqa: E402

torch.manual_seed(0)
q = dict(w=torch.randn(40, 30), bias=torch.randn(30), head=torch.randn(1, 30))
e = {n: x + torch.randn_like(x) for n, x in q.items()}
got = dict(k.variants(q, e, 0))
assert tuple(got) == k.VARIANTS
S = torch.linalg.svdvals(e["w"] - q["w"])
assert torch.isclose((got["rank2"]["w"] - q["w"]).norm(), S[:2].norm(), rtol=1e-4)
assert torch.isclose((got["random_tail"]["w"] - q["w"]).norm(), S[:16].norm(), rtol=1e-4)
assert torch.linalg.matrix_rank(got["random_tail"]["w"] - q["w"], rtol=1e-4) == 16
assert all(torch.allclose(got[m][n], e[n]) for m in ("rank2", "rank16", "random_tail") for n in ("bias", "head"))
print("ok")
