"""The passages exp39 puts into negative places (decoy arm and hard arm), with their texts. Imports the repository's code
to rebuild the pairs on CPU; fits and scores nothing; writes only into OUT_DIR.

usage: python export_train_negs.py REPO_ROOT musique_ans_v1.0_train.jsonl OUT_DIR"""
import contextlib, json, sys
from pathlib import Path
with contextlib.suppress(ImportError):
    import torch  # noqa: F401 - as test_code.py does, before numpy
import numpy as np
sys.dont_write_bytecode = True
repo, data, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
sys.argv = sys.argv[:1]
exp = repo / "experiments"
sys.path.insert(0, str(exp / "exp39_decoy_negatives"))
import exp39_kaggle as m
m.use(exp)
import exp37_kaggle as y
import exp38_kaggle as e38
import train as exp12
from data import paragraphs_of

everything = [json.loads(line) for line in open(data, encoding="utf8")]
fit = e38.fitted_questions(everything, exp)
plan = m.manifest(y, exp12.examples, fit)
assert {k: plan["totals"][k] for k in m.EXPECTED} == m.EXPECTED, plan["totals"]

items = []
for z in plan["steps"]:
    r = fit[z["question"]]
    ps = paragraphs_of(r)[1]
    dec = r["question_decomposition"]
    steps = [[__import__("re").sub(r"#(\d+)", lambda g: "[" + dec[int(g[1]) - 1]["answer"] + "]", d["question"]), d["answer"]] for d in dec]
    for arm in ("decoy", "hard"):
        for place in z["places"]:
            i = z["negatives"][arm][place]
            items.append((dict(id=r["id"], question=r["question"], steps=steps, passage=ps[i]),
                          dict(arm=arm, question_index=z["question"], step=z["step"] + 1, passage_index=i, place=place)))
order = np.random.default_rng(20270102).permutation(len(items))
out.mkdir(parents=True, exist_ok=True)
json.dump([dict(n=n, **items[j][0]) for n, j in enumerate(order)], open(out / "train_negs.json", "w", encoding="utf8"), ensure_ascii=False)
json.dump([dict(n=n, **items[j][1]) for n, j in enumerate(order)], open(out / "train_negs_key.json", "w", encoding="utf8"))
print(len(items), "pairs;", sum(k["arm"] == "decoy" for _, k in items), "decoy arm")
