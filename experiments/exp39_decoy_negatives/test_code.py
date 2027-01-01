"""Checks of exp39_kaggle.py without a GPU or the real models.

    python -B test_code.py [--real]

--real also builds the pairs and the question sets from the real MuSiQue file (exp08's data folder, numpy only) and checks
the counts of PROTOCOL.md. With torch, transformers and safetensors installed, exp37, exp38 and then exp39 (smoke and full,
with 40 fitting questions and two seeds) run end to end on invented questions with tiny random models.
"""
import contextlib
import importlib.util
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

with contextlib.suppress(ImportError):
    import torch  # noqa: F401 - before numpy, or some CPU builds do not find their own library

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REAL = "--real" in sys.argv
sys.argv = [sys.argv[0]]
sys.path[:0] = [str(HERE)]
import exp39_kaggle as m  # noqa: E402

m.use(EXP)
import exp25_kaggle as x  # noqa: E402
import exp37_kaggle as y  # noqa: E402
import exp38_kaggle as e38  # noqa: E402
import train as exp12  # noqa: E402


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    argv = sys.argv
    sys.argv = [argv[0], str(EXP)]
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.argv = argv
    return mod


t37 = load_module("test37", EXP / "exp37_name_swap/test_code.py")
t38 = load_module("test38", EXP / "exp38_decoy_names/test_code.py")


def check_plan(rows, plan):
    from data import chain, paragraphs_of, query

    for z in plan["steps"]:
        r, t = rows[z["question"]], z["step"]
        ps, ch = paragraphs_of(r)[1], chain(r)
        drawn, dec, hard = z["negatives"]["random"], z["negatives"]["decoy"], z["negatives"]["hard"]
        changed = [k for k in range(6) if dec[k] != drawn[k]]
        assert changed == [k for k in range(6) if hard[k] != drawn[k]] == sorted(z["places"]) and len(changed) == z["m"]
        for neg in (drawn, dec, hard):
            assert len(set(neg)) == 6 and not set(neg) & set(ch)
        assert z["negatives"]["all"] == [i for i in range(len(ps)) if i not in ch]
        assert set(drawn) & set(z["decoys"]) <= set(dec) & set(hard)  # drawn decoys stay
        assert all(dec[k] in z["decoys"] and hard[k] not in z["decoys"] and hard[k] not in drawn for k in changed)
        if not z["short"]:
            assert sum(i in z["decoys"] for i in dec) == min(6, len(z["decoys"]))
        assert t > 0 or (not z["decoys"] and z["m"] == 0)
        if z["m"]:
            words = y.long_words(query(r["question"], [ps[i] for i in ch[:t]]))
            share = lambda i: len(words & y.long_words(ps[i]))
            left = [i for i in range(len(ps)) if i not in ch and i not in drawn and i not in z["decoys"] and i not in hard]
            assert min(share(hard[k]) for k in changed) >= max((share(i) for i in left), default=0)


def test_pairs(rows):
    fit = e38.fitted_questions(rows, EXP)
    plan = m.manifest(y, exp12.examples, fit)  # asserts: random equals exp12's list; queries, labels and order equal
    check_plan(fit, plan)
    for mode in ("iter", "ctrl"):
        assert m.arm_pairs(fit, mode, "random", plan["steps"]) == exp12.examples(fit, mode)
    assert plan["totals"]["changed"] > 0 and plan["totals"]["steps_with_decoy"] > 0
    print("pairs:", plan["totals"])


def real_counts():
    everything = [json.loads(v) for v in (EXP / "exp08_musique/data/musique_ans_v1.0_train.jsonl").open(encoding="utf8")]
    by = {r["id"]: r for r in everything}
    fit = e38.fitted_questions(everything, EXP)
    plan = m.manifest(y, exp12.examples, fit)
    check_plan(fit, plan)
    assert {k: plan["totals"][k] for k in m.EXPECTED} == m.EXPECTED, plan["totals"]
    assert (plan["totals"]["drawn_decoys"], plan["totals"]["steps_with_decoy"]) == (412, 484)
    record, _ = e38.saved_exp37(EXP / "exp37_name_swap/results")
    whole = {r["id"]: g for r, g in zip(everything, x.linked_groups(everything))}
    design = m.cohorts(y, record, by, {whole[r["id"]] for r in fit}, set(), set())
    assert {k: len(v) for k, v in design.items()} == m.COHORTS
    assert sum(q["linked_to_training"] for q in design["decoy"]) == 409
    from collections import Counter

    print("unnamed titles:", {k: dict(sorted(Counter(q["unnamed"] for q in v).items())) for k, v in design.items()})
    retired = json.loads((HERE / "retired.json").read_bytes())["ids"]
    reserve = set(json.loads((EXP / "exp19_evidence_controls/allocation.json").read_bytes())["reserve"])
    reserve -= {v[0] for v in json.loads((EXP / "exp20_role_contrast/natural.json").read_bytes())}
    reserve -= {v[0] for v in json.loads((EXP / "exp21_benefit_by_rank/allocation.json").read_bytes())["test"]}
    assert retired == sorted(reserve & {r["id"] for r in record if "dropped" not in r}) and len(retired) == 98
    print("real file: counts, cohorts and retired questions equal the protocol's")


def fake(gain, over_random, guard, n=744, seeds=m.SEEDS):
    """gain: exact set of decoy over hard; over_random: over random; guard: decoy over random on the guard questions."""
    rng = np.random.default_rng(0)
    q = lambda i, extra: dict(id=f"q{i}", chain=[0, 1], group=i // 3, whole_file_group=i // 6, hops=2 + i % 3, unnamed=i % 4 % 3) | extra
    design = dict(decoy=[q(i, dict(decoys=[2], linked_to_training=i % 2 == 0, support_in_training=i % 5 == 0,
                                   decoy_added_in_training=i % 7 == 0)) for i in range(n)], guard=[q(i, {}) for i in range(n, n + 1300)])
    raw = []
    base = dict(decoy=0.4 + over_random, hard=0.4 + over_random - gain, random=0.4, all=0.4 + over_random)
    for s in seeds:
        u, v = rng.random(n), rng.random(1300)
        for arm in (*m.ARMS, m.EXTRA):
            for sel in m.SELECTORS:
                sets = lambda w, rate: [[0, 1, 3, 4, 5] if z < rate else [0, 2, 1, 4, 5] for z in w]
                part = dict(picks={c: sets(u, base[arm]) for c in m.CONDITIONS}, gold=[dict(support=1.0, decoys=[0.0, 2.0])] * n)
                if sel == "iterative":
                    part["first_step"] = {c: sets(u, 0.4) for c in m.CONDITIONS}
                rate = 0.6 + (guard if arm == "decoy" else 0.0)
                raw.append(dict(arm=arm, selector=sel, seed=s, decoy=part, guard=dict(picks=dict(original=sets(v, rate)))))
    return raw, design


def test_analysis():
    for gain, over, guard, want in ((0.08, 0.08, 0.0, "supported"), (0.0, 0.08, 0.0, "rejected"), (0.08, 0.08, -0.08, "trade"),
                                    (0.08, 0.0, 0.0, "inconclusive")):
        raw, design = fake(gain, over, guard)
        z = m.analyze(raw, design)
        a = z["primary"]["linked_groups"]
        assert z["decision"] == want, (gain, over, guard, a)
        assert abs(a["decoy_minus_hard"]["mean"] - gain) < 0.01 and abs(a["guard_decoy_minus_random"]["mean"] - guard) < 0.01
        assert abs(z["secondary"]["decoy_picked"]["mean"] + gain) < 0.01 and "not_linked_to_training" in z["described"]["subsets_of_the_primary"]
        json.dumps(z, allow_nan=False)
    assert z["described"]["all_arm"]["iterative"]["decoy_minus_all"]["n"] == 744
    by = z["described"]["by_unnamed_titles"]
    assert set(by) == {"0", "1", "2"} and sum(v["decoy"]["n"] for v in by.values()) == 744 and sum(v["guard"]["n"] for v in by.values()) == 1300
    less = m.analyze([r for r in raw if r["arm"] != "all"], design)  # the fourth arm has no part in the marks
    assert less["decision"] == z["decision"] and less["described"]["all_arm"] == "incomplete" and less["primary"] == z["primary"]
    assert less["secondary"] == z["secondary"]
    assert m.analyze([r for r in raw if (r["arm"], r["seed"]) != ("hard", 4)], design)["decision"] == "incomplete"
    smoke = m.analyze([r for r in raw if r["seed"] == 0], design, smoke=True)
    assert smoke["decision"] == "smoke: no decision" and "primary" not in smoke
    # seeds that disagree widen the interval
    d = np.zeros((5, 60))
    d[0] = 1.0
    wide = m.interval(d, np.arange(60))
    assert wide["ci"][0] == 0.0 and wide["ci"][1] >= 0.4
    print("analysis: supported, rejected, trade, inconclusive, incomplete, smoke, and seed variation")


def test_end_to_end(rows, folder, a1, hashes):
    t38.both(rows, folder / "tiny", a1, hashes)  # exp37 and exp38 on the invented questions: their saved files
    out38 = Path(e38.OUT)
    exp = folder / "tiny/experiments"
    for name in ("exp38_decoy_names/results",):
        shutil.copytree(out38, exp / name)
    m.DEV, m.OUT = "cpu", str(folder / "out39")
    m.provision = lambda: (exp, a1, folder / "models", folder / "tiny/train.jsonl", hashes)
    m.SEEDS, m.N_FIT, m.SMOKE_FIT = (0, 1), 40, 24
    run = lambda flags: t38.run(m, flags)[0]

    smoke = run(["--smoke"])
    assert smoke["decision"] == "smoke: no decision" and "primary" not in smoke
    assert not list((folder / "out39_smoke/models").iterdir())
    design = json.loads((folder / "out39_smoke/design.json").read_bytes())
    fitted = {r["id"] for r in rows}
    assert all(q["id"] in fitted for v in design.values() for q in v)
    print("smoke: fitting questions only, no decision")

    results = run([])
    out = Path(m.OUT)
    load = lambda n: json.loads((out / n).read_bytes())
    meta, raw = load("run.json"), [json.loads(v) for v in (out / "raw.jsonl").read_text().splitlines()]
    assert not meta["failures"] and len(raw) == 16 and results["replay"]["valid"], meta["failures"]
    assert results["replay"]["share_with_another_set"] == 0.0 and results["decision"] in ("supported", "rejected", "trade", "inconclusive")
    assert len({z["model_sha256"] for z in raw}) == 16, "two arms gave the same model"
    assert run(["--analyze", str(out)]) == load("results.json")
    print("end to end: 16 fits, replay equal, decision", results["decision"])

    for z in raw[-3:]:
        (out / f"done_{z['arm']}_{z['selector']}_{z['seed']}.json").unlink()
    again = run([])
    assert len(load("run.json")["reused"]) == 13 and set(load("run.json")["fits"]) and len(load("run.json")["fits"]) == 3
    assert again["primary"] == results["primary"]
    print("resume: thirteen reused, three fitted again, same primary")


if __name__ == "__main__":
    invented = t37.invented_rows()
    test_pairs(invented)
    test_analysis()
    if REAL:
        real_counts()
    parts = t37.torch_parts()
    if parts:
        with tempfile.TemporaryDirectory() as tmp:
            a1, hashes = t37.tiny(*parts, Path(tmp))
            test_end_to_end(invented, Path(tmp), a1, hashes)
    print("all checks passed")
