"""Branch B on saved real scores (exploratory): answer with the one-shot top k, and run the iterative selector only when
the one-shot margin (score k minus score k+1) is small. Compared with routing the same share at random.

    python3 -I -B route.py <HippoRAG reproduce/dataset> <qualiusp2026 clone>
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ns", HERE / "neural_stack.py")
ns = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ns)

rows = ns.load(Path(sys.argv[2]))
g = ns.linked(rows)
k = np.array([len(r["gold"]) for r in rows])
one = np.array([set(r["oneshot"]) == set(r["gold"]) for r in rows], float)
it = np.array([set(r["iterative"]) == set(r["gold"]) for r in rows], float)
saved = ns.saved(Path(sys.argv[2]))
margin = np.array([saved[r["id"]][1][len(r["gold"]) - 1] - saved[r["id"]][1][len(r["gold"])] for r in rows])
cost = np.array([sum(20 - t for t in range(n)) for n in k])  # iterative passes, on top of the 20 of the one-shot
order = np.argsort(margin, kind="stable")
out = dict(questions=len(rows), groups=int(g.max() + 1), oneshot=round(100 * one.mean(), 1), iterative=round(100 * it.mean(), 1),
           iterative_passes=round(float(cost.mean()), 1), by_share={})
for share in (0.25, 0.5, 0.75):
    send = np.zeros(len(rows), bool)
    send[order[: int(round(share * len(rows)))]] = True
    routed = np.where(send, it, one)
    chance = one + share * (it - one)  # the same share sent at random, in expectation
    out["by_share"][f"{int(100 * share)}%"] = dict(
        exact=round(100 * float(routed.mean()), 1), random_routing=round(100 * float(chance.mean()), 1),
        mean_passes=round(float(20 + (send * cost).mean()), 1),
        routed_minus_random=ns.compare(routed, chance, g), routed_minus_iterative=ns.compare(routed, it, g))
(HERE / "route.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out))
