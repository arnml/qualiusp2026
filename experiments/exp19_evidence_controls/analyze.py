"""Registered analysis of raw.jsonl. Written before any model was fitted or scored."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent
SEEDS = (0, 1, 2)
DRAWS = 10000


def analyze(raw):
    from roles import FAMILIES, build

    alloc = json.loads((HERE / "allocation.json").read_bytes())
    ids, group = zip(*alloc["test"])
    group = np.array(group)
    hops = np.array([int(i[0]) for i in ids])
    G = group.max() + 1
    draws = np.random.default_rng(19).integers(0, G, (DRAWS, G))
    size = np.bincount(group, minlength=G)

    def boot(x):
        return np.bincount(group, x, G)[draws].sum(1) / size[draws].sum(1)

    def est(x, level=95):
        a = (100 - level) / 2
        return dict(mean=float(np.mean(x)), ci=np.percentile(boot(np.asarray(x, float)), [a, 100 - a]).tolist(), level=level)

    def get(m, key):
        return np.array([raw[m, s][key] for s in SEEDS], float)

    res = dict(n=len(ids), groups=int(G), hops={int(h): int((hops == h).sum()) for h in (2, 3)})

    # Test 1. Does the content of the training evidence matter once format, length and wording are matched?
    def content(m):
        d = get(m, "final_correct") - get("mismatched", "final_correct")
        e = est(d.mean(0), 97.5)
        e["by_seed"] = d.mean(1).tolist()
        lo, hi = e["ci"]
        positive = lo > 0 and min(e["by_seed"]) > 0
        e["decision"] = ("detectable but below 5 points" if positive and hi < 0.05 else
                         "supported" if positive else "rejected" if hi < 0.05 else "inconclusive")
        return e

    # Test 2. Does the choice follow the role when names and words are held fixed?
    fam = np.array([i["family"] for i in build()])
    cue = np.array([i["cue"] for i in build()])
    F = len(FAMILIES)

    def correct(m, seeds=SEEDS):
        z = np.array([raw[m, s]["roles"] for s in seeds])
        sign = np.array([1, 1, -1, -1, 1, -1])
        w = z[:, :, :6] * sign
        return np.where(w > 0, 1.0, np.where(w == 0, 0.5, 0.0))

    def family_mean(x, mask=None):
        mask = np.ones(len(fam), bool) if mask is None else mask
        return np.array([x[mask & (fam == f)].mean() for f in range(F)])

    def tci(v, level):
        h = student.ppf(0.5 + level / 200, F - 1) * v.std(ddof=1) / F**0.5
        return dict(mean=float(v.mean()), ci=[float(v.mean() - h), float(v.mean() + h)], level=level)

    def relation(m, seeds=SEEDS):
        c = correct(m, seeds).mean(0)
        e = tci(family_mean(c[:, :4].mean(1)), 97.5)
        strata = [[float(c[cue == q, 4 + p].mean()) for p in (0, 1)] for q in (0, 1)]  # wording x person
        e["single_name_check"] = dict(mean=float(c[:, 4:].mean()), by_wording_and_person=strata)
        lo, hi = e["ci"]
        e["decision"] = ("not interpretable" if np.min(strata) < 0.8 else
                         "above chance but below 60%" if lo > 0.5 and hi < 0.6 else
                         "supported" if lo > 0.5 else "rejected" if hi < 0.6 else "inconclusive")
        full = correct(m, seeds)[:, :, :4]
        e["descriptive"] = dict(
            all_four=float((full == 1).all(2).mean()),
            both_directions=float(np.mean([(full[:, :, [0, 2]] == 1).all(2).mean(), (full[:, :, [1, 3]] == 1).all(2).mean()])),
            shared_cue=float(c[cue == 0, :4].mean()), paraphrase=float(c[cue == 1, :4].mean()),
            by_wording_and_order=[[float(c[cue == q][:, o].mean()) for o in ([0, 2], [1, 3])] for q in (0, 1)],
            asked_first=float(c[:, [0, 2]].mean()), asked_second=float(c[:, [1, 3]].mean()),
            by_seed=[float(correct(m, [s])[0, :, :4].mean()) for s in seeds],
            by_family=family_mean(c[:, :4].mean(1)).round(3).tolist())
        return e

    res["primary"] = dict(content=content("evidence"), relation=relation("evidence"))
    res["graft_after_primary"] = dict(content=content("rank2"), relation=relation("rank2"))
    names = ("question_only", "mismatched", "evidence", "rank2", "vectors_only")
    res["relation_descriptive"] = {m: relation(m) for m in names} | {"hotpot_start": relation("hotpot_start", (0,))}

    table, rec = {}, {}
    for m in names:
        table[m] = {k: float(get(m, k).mean()) for k in ("final_correct", "final_names", "final_empty")}
        for k in ("iterative", "oneshot"):
            table[m][k + "_recall5"] = float((get(m, k) <= 5).mean())
            table[m][k + "_recall_gold_plus_1"] = float((get(m, k) <= hops + 1).mean())
    res["table"] = table
    for label, cut in (("recall5", 5), ("recall_gold_plus_1", hops + 1)):
        hit = {m: (get(m, "iterative") <= cut).astype(float) for m in names}
        gap = hit["evidence"] - hit["question_only"]
        rec[label] = dict(gap=est(gap.mean(0)), gap_by_seed=gap.mean(1).tolist())
        for m in ("mismatched", "rank2", "vectors_only"):
            top = hit[m] - hit["question_only"]
            b = boot(gap.mean(0))
            r = np.where(b > 0, boot(top.mean(0)) / np.where(b > 0, b, 1), 0)
            rec[label][m] = dict(share=float(top.mean() / gap.mean()), ci=np.percentile(r, [2.5, 97.5]).tolist(),
                                 by_seed=(top.mean(1) / gap.mean(1)).tolist())
        one = (get("question_only", "oneshot") <= cut).astype(float)
        rec[label]["utility_vs_question_only_oneshot"] = {
            m: est((hit[m] - one).mean(0)) | {"by_seed": (hit[m] - one).mean(1).tolist()}
            for m in ("evidence", "rank2", "mismatched")}
    res["iterative_gap"] = rec
    res["secondary"] = dict(
        evidence_correct_minus_empty=est((get("evidence", "final_correct") - get("evidence", "final_empty")).mean(0)),
        rank2_correct_minus_empty=est((get("rank2", "final_correct") - get("rank2", "final_empty")).mean(0)),
        mismatched_correct_minus_empty=est((get("mismatched", "final_correct") - get("mismatched", "final_empty")).mean(0)),
        evidence_correct_minus_question_only_empty=est((get("evidence", "final_correct") - get("question_only", "final_empty")).mean(0)),
        rank2_correct_minus_question_only_empty=est((get("rank2", "final_correct") - get("question_only", "final_empty")).mean(0)),
        evidence_correct_minus_names=est((get("evidence", "final_correct") - get("evidence", "final_names")).mean(0)),
        rank2_correct_minus_names=est((get("rank2", "final_correct") - get("rank2", "final_names")).mean(0)),
        content_by_hops={int(h): float((get("evidence", "final_correct") - get("mismatched", "final_correct"))[:, hops == h].mean()) for h in (2, 3)})
    return res


if __name__ == "__main__":
    raw = {(z["model"], z["seed"]): z for z in map(json.loads, open(sys.argv[1]))}
    assert len(raw) == 16
    r = analyze(raw)
    text = json.dumps(r, indent=1)
    Path(sys.argv[1]).with_name("results.json").write_text(text + "\n")
    print(text)
