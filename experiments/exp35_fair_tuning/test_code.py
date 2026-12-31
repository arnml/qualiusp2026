"""Code checks on made-up values; no model, no data. uv run python test_code.py"""
import numpy as np

from analyze import ARCHS, analyze
from exp35_kaggle import LADDER, START, chosen, schedule, wanted

assert wanted("direct16", {}) == list(START["direct16"])
assert wanted("direct16", {1e-4: .1, 3e-4: .2, 1e-3: .3}) == [3e-3]
assert wanted("direct16", {1e-4: .1, 3e-4: .3, 1e-3: .2}) == []
assert wanted("continued", {2e-5: .3, 1e-4: .2, 3e-4: .1, 1e-3: 0}) == [1e-5, 3e-5]
assert wanted("continued", {2e-5: .2, 1e-4: .3, 3e-4: .1, 1e-3: 0}) == [3e-5]
assert chosen({1e-4: .2, 3e-4: .2}) == 1e-4
assert wanted("direct16", {1e-4: 0, 3e-4: 0, 1e-3: .1, 3e-3: .2, 1e-2: .3, 3e-2: .4}) == []  # end of the ladder


class Done:
    def __init__(self):
        self.poll, self.kill = lambda: 0, lambda: None


launched = []
best = dict(direct16=3e-3, continued=1e-5)
score = lambda a: -abs(np.log(a[4]) - np.log(best[a[3]]))
tick = iter(range(10**6))
got = schedule(2, lambda gpu, a: (launched.append(a), Done())[1], lambda: next(tick), 10**9, score,
               archs=("minilm6",), seeds=(0, 1, 2), wait=lambda: None)
runs = [a for a in launched if a[0] == "run"]
assert [a[4] for a in launched if a[0] == "ref"] == [2e-5] * 3
assert not got["failed"] and len(runs) == 6 and {(a[3], a[4]) for a in runs} == set(best.items())
assert len(launched) == len({(a[0], a[2], a[3], a[4]) for a in launched})
tried = {arm: {a[4] for a in launched if a[0] == "select" and a[3] == arm} for arm in best}
assert {1e-2} <= tried["direct16"] and {3e-6} <= tried["continued"] and all(v <= set(LADDER) for v in tried.values())


def records(leads):
    out = []
    for a, lead in zip(ARCHS, leads):
        for s in range(3):
            for m, share in (("direct16", .5 + lead), ("continued", .5)):
                ranks = [2 if i < round(share * 1000) else 9 for i in range(1000)]
                out.append(dict(arch=a, model=m, seed=s, lr=1e-4, iterative=ranks, pin="p", pair_hash="h", held_hash="g"))
    return out


groups = list(range(1000))
assert analyze(records([.02, .015, .03, 0]), groups)["verdict"] == "pass"
assert analyze(records([.02, .01, .03, 0]), groups)["verdict"] == "fail"
assert analyze(records([.02, .02]), groups)["verdict"] == "not established"
# a held-out run never starts while a rate of its model is still being tried
from exp35_kaggle import next_tasks, select_key

state = dict(archs=("minilm6",), seeds=(0,), score={})
done = {"q minilm6 0"}
for arm, rates in (("direct16", {1e-4: .1, 3e-4: .3, 1e-3: .2}),
                   ("continued", {1e-5: .4, 3e-6: .1, 2e-5: .3, 1e-4: .2, 3e-4: .1, 1e-3: 0})):
    for v, x in rates.items():
        state["score"][select_key("minilm6", arm, v)] = x
        done.add(select_key("minilm6", arm, v))
assert not next_tasks(state, done, set(), {select_key("minilm6", "continued", 3e-5)})
assert [t[1][0] for t in next_tasks(state, done, set())] == ["run", "run", "ref"]
print("ok")
