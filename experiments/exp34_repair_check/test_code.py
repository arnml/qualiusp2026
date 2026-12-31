"""Code checks on made-up scores; no model, no data. uv run python test_code.py"""
from check import is_case, pairs, position_auc, repair, summarize

gold = {0, 1}
order = [0, 2, 3, 1, 4]  # right, wrong, wrong; the missing one comes fourth
assert is_case(order, gold)
assert not is_case([0, 2, 1], gold) and not is_case([2, 0, 3], gold) and not is_case([1, 0, 2], gold)
value = {0: 9, 2: 5, 1: 4, 3: 3, 4: 1}
got = repair(lambda prefix, cands: [value[c] for c in cands], order, gold)
assert got == {"dropped": 2, "same_pick": True, "recovered": True, "first_new_ok": True}
value[3] = 4.5
got = repair(lambda prefix, cands: [value[c] for c in cands], order, gold)
assert got["recovered"] is False
auc, s, wrong = pairs(lambda prefix, cands: [value[c] for c in cands], order, gold)
assert auc == 1.0 and wrong == [False, True]
three, s, wrong = pairs(lambda prefix, cands: [{0: 1, 1: 3, 2: 2}[cands[0]]], [0, 1, 2], {0, 1, 5})
assert three == 0.5 and wrong == [False, False, True]
assert position_auc([False, True]) == 1.0 and position_auc([True, False]) == 0.0
case = {"k": 2, "picks": [0, 2], "loo": [9, 5], "wrong": [False, True], "auc": 1.0, "dropped": 2,
        "same_pick": True, "recovered": True, "first_new_ok": True}
rows = [case | {"split": "holdout"}, case | {"split": "test"}, {"split": "test", "k": 3}, {"split": "holdout", "k": 3}]
rows += [dict(case, split="test", k=3)]
out = summarize(rows)
assert out["all"]["recovered_of_all"] == 0.6 and out["all"]["recovered_of_all_score_names_the_drop"] == 0.6
assert out["decision"] == {"repair": True, "spotting": False}  # position alone already gets 1.0
assert summarize([r | {"same_pick": False} if "auc" in r else r for r in rows])["decision"].startswith("check failed")
print("ok")
