"""Checks of analyze.py and the scheduler; of the low-rank change when torch is installed."""
import numpy as np

import analyze as a
import exp32_kaggle as k

N = 300
group = [i // 3 for i in range(N)]
arr = lambda share: np.tile((np.arange(N) % 100 < round(100 * share)).astype(float), (3, 1))


def arch(direct=0.65, **other):
    shares = dict(full=0.65, rank16_graft=0.64, one_shot=0.40, direct16=direct, direct16_own_one_shot=0.45,
                  direct16_question=0.45, question_one_shot=0.55, refit_one_shot=0.40, continued=0.66) | other
    return a.analyze_arch({m: arr(v) for m, v in shares.items() if v is not None}, group)


good = arch()
assert all(t["status"] == "passes" for t in good["tests"].values()), good["tests"]
short = arch(direct=0.45)
assert short["tests"]["reaches_full"]["status"] == "fails" and short["tests"]["evidence_needed"]["status"] == "fails"
missing = arch(continued=None)
assert missing["tests"]["rank_does_not_limit"]["status"] == "not run"
v = a.verdicts(dict.fromkeys(a.ARCHS, good))
assert all(v[t]["verdict"] == "holds across models" for t in a.TESTS)
v = a.verdicts(dict(dict.fromkeys(a.ARCHS, good), electra=short, tinybert=missing))
assert v["reaches_full"]["verdict"] == "contradicted in some model"
assert v["rank_does_not_limit"]["by_model"].keys() == set(a.ARCHS) - {"tinybert"}
assert a.verdicts(dict(minilm6=good, tinybert=good))["reaches_full"]["verdict"] == "not testable"

# scheduler: dependencies, one task per GPU, deadline, a failed task
keys = [t[0] for t in k.plan()]
assert len(keys) == len(set(keys)) and all(set(w) <= set(keys[:i]) for i, (_, _, w) in enumerate(k.plan()))


class Proc:
    def __init__(self, code):
        self.code = code

    def poll(self):
        return self.code

    def kill(self):
        pass


def simulate(deadline, fail=None):
    now, order = [0], []

    def launch(gpu, args):
        order.append(args)
        return Proc(1 if args == fail else 0)

    def wait():
        now[0] += 1

    return k.schedule(k.plan(), 2, launch, lambda: now[0], deadline, wait), order


got, order = simulate(10**9)
assert len(got["done"]) == len(keys) and not got["failed"] and not got["not_run"]
got, order = simulate(200)  # only tasks whose estimate fits are launched
assert got["not_run"] and all(k.SLACK * k.estimate(t) <= 200 for t in order)
hung = k.schedule(k.plan(), 2, lambda g, t: Proc(None), iter(range(10**6)).__next__, 500, lambda: None)
assert hung["failed"] and not hung["done"]
got, order = simulate(10**9, ("select", "minilm6", 0, "0.0003"))
assert got["failed"] == ["select minilm6 0.0003"]
assert {t for t in got["not_run"]} == {f"run minilm6 {s} {m}" for s in (0, 1, 2) for m in ("direct16", "direct16_question")}

try:
    import torch
except ModuleNotFoundError:
    print("ok (low-rank change not checked: no torch)")
    raise SystemExit

torch.manual_seed(0)
m = torch.nn.Sequential(torch.nn.Embedding(50, 30), torch.nn.Linear(30, 40), torch.nn.Linear(40, 1))
x = torch.arange(6)
before, y = {n: p.detach().clone() for n, p in m.named_parameters()}, m(x).detach()
factors = k.add_low_rank(m, 16, 0)
assert len(factors) == 4 and torch.allclose(m(x), y)
assert {n for n, p in m.named_parameters() if p.requires_grad} >= {"1.bias", "2.weight", "2.bias"}
opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=0.05)
for _ in range(5):
    opt.zero_grad()
    ((m(x) - 1) ** 2).mean().backward()
    opt.step()
out = m(x).detach()
k.merge_low_rank(m)
assert torch.allclose(m(x), out, atol=1e-5) and set(dict(m.named_parameters())) == set(before)
for n in ("0.weight", "1.weight"):
    S = torch.linalg.svdvals(m.get_parameter(n).detach() - before[n])
    assert S[0] > 0 and S[16] < 1e-3 * S[0]
print("ok")
