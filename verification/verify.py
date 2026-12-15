"""Run from a public clone with uv run --project experiments/exp17_hotpot_audit --frozen python verification/verify.py."""
from pathlib import Path
from math import comb
import hashlib
import json
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
AUDIT = EXP / "exp17_hotpot_audit"
sys.path.insert(0, str(AUDIT))
from analyze import evaluate, load, sensitivity, unpack  # noqa: E402

if not __debug__:
    raise RuntimeError("Run without Python optimization so checks are active")


def folder(n):
    path, = EXP.glob(f"exp{n:02d}_*")
    return path


def splits():
    original = set()
    for i in range(2, 8):
        ids = load(folder(i) / "split_ids.json")
        assert len(set(ids["dev"])) == 1000 and len(set(ids["test"])) == 400
        original.update(ids["dev"] + ids["test"])
    pool = set(load(AUDIT / "pool_ids.json"))
    assert len(original) == 1400 and len(pool) == 4000 and not original & pool
    previous = load(folder(16) / "split_ids.json")
    current = load(AUDIT / "split_ids.json")
    used = original | pool
    for name, expected, overlap in [("hp_tune", 300, 202), ("hp_test", 1000, 665)]:
        ids = set(previous[name])
        assert len(ids) == expected and not original & ids and len(pool & ids) == overlap
        used.update(ids)
    assert len(used) == 5833
    for name, n in [("hp_tune", 150), ("hp_test", 700)]:
        ids = current[name]
        assert len(ids) == len(set(ids)) == n and not used.intersection(ids)
        used.update(ids)
    order = current["hp_tune"] + current["hp_test"]
    assert order == sorted(order, key=lambda x: hashlib.sha256(("exp17:" + x).encode()).digest())
    print("Historical pool overlap reproduced. Exp17 disjoint from known manifests.")


def musique():
    m = {i: load(folder(i) / "split_ids.json") for i in range(8, 16)}
    assert m[12]["train"] == m[9]["train"]
    train = m[12]["train"]
    selected = {train[i] for i in np.random.default_rng(9).permutation(len(train))[:1000]}
    holdout = set(m[10]["holdout"])
    assert set(train) - selected == holdout == set(m[13]["router_train"]) == set(m[14]["router_train"])
    assert m[13] == m[15] and m[13]["dev_fresh"] == m[14]["dev_fresh"]
    assert set(m[13]["f4_dev"]) <= set(m[13]["dev_fresh"])
    for i in range(9, 13):
        assert set(m[i]["dev300"]) <= set(m[8]["dev"])
        assert set(m[i]["test"]) == set(m[8]["test"])
    groups = [m[8]["dev"], m[8]["test"], m[8]["pool"], train, m[13]["dev_fresh"], m[13]["f4_train"],
              m[14]["b_train"], m[14]["b_tune"], m[14]["b_eval"]]
    assert len(set().union(*groups)) == sum(map(len, groups))
    print("MuSiQue development reuse, train allocation and router partitions verified.")


def hit(n, split, config):
    d = folder(n)
    size = len(load(d / "split_ids.json")[split])
    key = split + "|" + config + ("|hit5" if n < 16 else "")
    return unpack(load(d / "results/hits_compact.json")[key], size)


def bootstrap(values, rng):
    n = len(values)
    return values[rng.integers(0, n, (5000, n))].mean(axis=1)


def paired(x, y, report, rng):
    diff = x - y
    b, c = (int((diff == v).sum()) for v in (1, -1))
    p = min(1., 2 * sum(comb(b+c, i) for i in range(min(b,c)+1)) / 2**(b+c))
    assert (b, c) == (report["only_x"], report["only_y"])
    np.testing.assert_allclose(p, report["p"])
    ci = np.percentile(bootstrap(diff, rng), [2.5, 97.5])
    np.testing.assert_allclose(ci, report["diff_ci95"], atol=5.1e-5)
    print(f"Paired recall difference {diff.mean():+.4f}, exact McNemar p={p:.6f}")


def early_controls():
    # Archived threshold rows used a nearby test grid point. Recover the
    # frozen baseline independently from both registered paired contrasts.
    for filename in ("chain_results_prereg.json", "chain_results.json"):
        policies = load(folder(7)/"results"/filename)["policies"]
        for key, expected in [("recall_0.9", (.9125, 383.0775)), ("recall_0.95", (.9475, 437.745))]:
            for variant in ("adaptive_text", "adaptive_full"):
                row = policies[key][variant]
                paired_diff = row["paired_vs_a1_thresh"]
                baseline = [row["test_"+m] - paired_diff[m+"_diff_mean"] for m in ("recall", "tokens")]
                np.testing.assert_allclose(baseline, expected, atol=1e-10, rtol=0)
    print("exp07 frozen baselines verified against both paired policies.")
    for run in ["o1_C_B5", "s2_C_B10", "s3_C_B50"]:
        row = load(folder(4) / "runs" / run / "mcnemar_dev1000.json")
        x, y = row["editor_only"], row["wanda_only"]
        p = min(1., 2 * sum(comb(x+y, i) for i in range(min(x,y)+1)) / 2**(x+y))
        np.testing.assert_allclose(p, row["mcnemar_exact_p"])
    path = folder(6) / "results/grafts_dev1000.jsonl"
    cost = {r["config"]: r["tok90"] for r in map(json.loads, path.read_bytes().splitlines())}
    fraction = (cost["A0"] - cost["lowrank_r4"]) / (cost["A0"] - cost["A1"])
    assert round(fraction, 3) == .804
    print(f"Exp04 matched-compute tests and exp06 token recovery ({fraction:.2%}) verified.")


def recovery():
    for i, key in [(12, "test"), (16, "tw_test"), (16, "hp_test")]:
        if key != "hp_test":
            rng = np.random.default_rng(0)
        rep = load(folder(i) / "results/results.json")
        b, g, t = [hit(i, key, k) for k in ("ctrl_iter", "g_r2", "iter_iter")]
        if i == 12:
            paired(t, hit(i, key, "ctrl_oneshot"), rep["primary"], rng)
            row, stat = rep["secondary"], "test_recovery"
        else:
            row, stat = rep[key[:2]]["test"], "recovery_r2"
        point = (g-b).sum() / (t-b).sum()
        idx = rng.integers(0, len(b), (5000, len(b)))
        base = b[idx].mean(axis=1)
        gap = t[idx].mean(axis=1) - base
        ratios = np.divide(g[idx].mean(axis=1)-base, gap, out=np.zeros_like(gap), where=gap>0)
        ci = np.percentile(ratios, [2.5,97.5])
        assert round(float(point), 3) == row[stat]
        np.testing.assert_allclose(ci, row[stat+"_ci95"], atol=.000501)
        print(f"exp{i} {key}: {point:.2%} [{ci[0]:.2%}, {ci[1]:.2%}]")
        bootstrap(t-b, rng)  # advance as in the original paired gap analysis
    x, y = [np.concatenate([hit(13, s, c) for s in ("f4_dev", "f4_train")])
            for c in ("iter_iter", "ctrl_oneshot")]
    paired(x, y, load(folder(13)/"results/results.json")["primary_4hop"], np.random.default_rng(0))
    assert sensitivity() == load(AUDIT/"results/sensitivity.json")
    hits = load(AUDIT/"results/hits.json")
    assert hits["pin"] == "8e7ecc2a489556956df6b693280b54bf90094610" and hits["reuse"] is False
    assert set(hits["hashes"]) == {"hp_iter", "hp_ctrl", "hp_ctrl_s1"}
    assert all(re.fullmatch("[0-9a-f]{64}", h) for h in hits["hashes"].values())
    result = evaluate(hits)
    assert result == load(AUDIT/"results/results.json")
    print(f"exp17 {result['verdict']}, test recovery {result['test']['recovery']:.2%}")


def conditioning():
    d = folder(18)
    manifest = load(d/"manifest.json")
    rows = manifest["rows"]
    old = {q for i in range(8,16) for ids in load(folder(i)/"split_ids.json").values() for q in ids}
    ids = {r[0] for r in rows}
    assert len(ids) == len(rows) == manifest["counts"]["selected"] == 491
    assert not ids & old
    assert [r[0] for r in rows] == sorted(ids, key=lambda q: hashlib.sha256(("exp18:"+q).encode()).hexdigest())
    for q, first, target, neg, n, donor, j, digest in rows:
        assert len({first,target,neg}) == 3 and {first,target,neg,j} <= set(range(20))
        assert 32 <= n <= 192 and donor in ids - {q} and re.fullmatch("[0-9a-f]{64}",digest)
    print("Exp18 IDs, donor membership, allocation order and candidate indices verified.")
    from runpy import run_path
    data = load(d/"results/hits.json")
    assert data["pin"] == "5b1e661dc4644fa5836a40cfc4bd515a16f78639"
    assert data["reuse"] is False and set(data["hashes"]) == {"m1_ctrl","m1_iter_s0"}
    assert all(re.fullmatch("[0-9a-f]{64}", s) for s in [data["tokenizer_sha"], *data["hashes"].values()])
    report = run_path(str(d/"analyze.py"))["analyze"](data)
    assert report == load(d/"results/results.json")
    print(f"exp18 {report['primary']}, interaction {100*report['contrasts']['interaction']['mean']:+.2f} points")


def sources():
    q = ROOT / "quali"
    bib = (ROOT/"bibli.bib").read_text(encoding="utf8")
    assert bib == (q/"bibli.bib").read_text(encoding="utf8")
    tex = "\n".join(p.read_text(encoding="utf8") for p in q.rglob("*.tex"))
    keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    cites = {k.strip() for group in re.findall(r"\\cite(?:online)?\{([^}]+)\}",tex) for k in group.split(",")}
    assert not cites - keys, cites - keys
    labels = re.findall(r"\\label\{([^}]+)\}",tex)
    assert len(labels) == len(set(labels))
    assert set(re.findall(r"\\(?:page)?ref\{([^}]+)\}",tex)) <= set(labels)
    for path in [ROOT/"README.md", EXP/"README.md", q/"EXPERIMENT_MAP.md", *ROOT.glob("research/*.md")]:
        for url in re.findall(r"\]\(([^)]+)\)",path.read_text(encoding="utf8")):
            if not url.startswith(("https:", "http:", "#")):
                assert (path.parent / url.split("#")[0]).exists(), (path,url)
    print(f"{len(cites)} citation keys, bibliography copies, labels and guide links verified.")


if __name__ == "__main__":
    splits()
    musique()
    conditioning()
    early_controls()
    recovery()
    sources()
