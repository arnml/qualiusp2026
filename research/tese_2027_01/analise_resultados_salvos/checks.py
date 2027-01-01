"""Where the errors are, and ceilings of cheap ideas, from saved rankings.  python3 -I -B checks.py REPO
EXPLORATORY: every number here was chosen after the results were known. CIs: bootstrap over linked groups."""
import json, sys
from collections import Counter
from itertools import combinations
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import claims as C

E, HERE = C.E, C.HERE; rng = np.random.default_rng(7); D = C.load(); x = D["x31"]; R = D["R"]; out = {}
pct = lambda v: round(100 * float(np.mean(v)), 1)


def ci(v, g):
    v = np.asarray(v, float); n = g.max() + 1
    b = C.boot(v[:, None], g, rng.integers(0, n, (10000, n)))[:, 0]
    return [pct(v), *(100 * np.percentile(b, [2.5, 97.5])).round(1).tolist()]


def auc(s, y, g=None):
    """P(score of a wrong one > score of a right one); y = 1 is wrong. Group bootstrap when g is given."""
    s, y = np.asarray(s, float), np.asarray(y, bool)
    def one(s, y):
        u, inv = np.unique(s, return_inverse=True); c = np.bincount(inv); r = np.cumsum(c) - (c - 1) / 2
        n1 = y.sum(); n0 = len(y) - n1; return (r[inv][y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    a = one(s, y)
    if g is None: return round(a, 3)
    idx = [np.flatnonzero(g == k) for k in range(g.max() + 1)]; b = []
    for _ in range(1000):
        i = np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))]); b.append(one(s[i], y[i]))
    return [round(a, 3), *np.percentile(b, [2.5, 97.5]).round(3).tolist()]


print("== A. exp31/32, 718 questions: where is the last missing support when the exact set fails?")
k = D["k31"]; g = D["g31"]
for a in C.ARCHS:
    for m, lab in (("evidence", "full"), ("new_direct16", "direct16")):
        rk = np.stack([R[a, s, m, "iterative"] for s in range(3)]); ok = rk <= k; bad = ~ok
        nxt = (rk == k + 1)
        o = dict(exact=pct(ok), missed_support_is_next=pct(nxt[bad]), within_next_3=pct((rk <= k + 3)[bad]), exact_with_one_extra_pick=pct(rk <= k + 1),
                 seeds_any=pct(ok.any(0)), seeds_all=pct(ok.all(0)), seed_mean=pct(ok))
        out[f"A {a} {lab}"] = o; print(f"  {a:15s} {lab:8s}", o)
print("== B. five models, full: shared errors")
ex = np.stack([x(a, "evidence") for a in C.ARCHS]); s0 = ex[:, 0]
strong = [0, 1, 2, 4]
out["B"] = dict(any_of_5_seed0=ci(s0.any(0), g), any_of_4_strong_seed0=ci(s0[strong].any(0), g), best_single=pct(s0.max(0) * 0 + s0[0]),
                all_wrong_all_models_and_seeds=ci(1 - ex.any((0, 1)), g), independent_any4=pct([1 - np.prod([1 - s0[i].mean() for i in strong])]),
                phi={f"{C.ARCHS[i]}-{C.ARCHS[j]}": round(float(np.corrcoef(s0[i], s0[j])[0, 1]), 2) for i, j in combinations(range(5), 2)},
                phi_same_model_two_seeds={a: round(float(np.mean([np.corrcoef(ex[i, s], ex[i, t])[0, 1] for s, t in ((0, 1), (0, 2), (1, 2))])), 2) for i, a in enumerate(C.ARCHS)})
fd = [np.stack([x(a, "evidence")[0], x(a, "new_direct16")[0], x(a, "new_continued")[0]]) for a in C.ARCHS]
out["B"]["any_of_full_direct_continued_seed0"] = {a: [pct(f[0]), pct(f[1]), pct(f.any(0))] for a, f in zip(C.ARCHS, fd)}
print(json.dumps(out["B"], indent=1))

print("== C. exp26 picks (3-4 hops, 3 seeds): vote, agreement as an error signal")
r26 = D["r26"]; g = D["g25"]; ids = D["ids25"]; kk = np.array([int(i[0]) for i in ids]); N = len(ids)
conds = ("e_only", "e_bridge", "q_only", "e_iter")
gold = [None] * N; known_sets = [dict() for _ in range(N)]
for r in r26:
    for c in conds + ("e_only_1pass",):
        for i, (p, e) in enumerate(zip(r["picks"][c], r[c])):
            known_sets[i][frozenset(p[:kk[i]])] = e
            if e: gold[i] = frozenset(p[:kk[i]])
have = np.array([z is not None for z in gold]); out["C"] = dict(gold_known=pct(have)); print("gold set recoverable (some arm and seed right) for", pct(have), "% of questions")
def right(i, s):
    """1, 0 or None when the saved data cannot tell"""
    if gold[i] is not None: return int(s == gold[i])
    return 0 if s in known_sets[i] else None
ei = np.array([r["e_iter"] for r in r26]); P = [[r["picks"]["e_iter"][i][:kk[i]] for r in r26] for i in range(N)]
sets = [[frozenset(p) for p in q] for q in P]
agree = np.array([max(Counter(s).values()) for s in sets]); J = np.array([np.mean([len(a & b) / len(a | b) for a, b in combinations(s, 2)]) for s in sets])
maj = []
for i, s in enumerate(sets):
    v = Counter(z for p in P[i] for z in p); first = {z: min(p.index(z) for p in P[i] if z in p) for z in v}
    maj.append(frozenset(sorted(v, key=lambda z: (-v[z], first[z], z))[:kk[i]]))
mr = [right(i, s) for i, s in enumerate(maj)]; unk = sum(z is None for z in mr); m0 = np.array([z or 0 for z in mr])
o = out["C"]; o["e_iter single seeds"] = [pct(z) for z in ei]; o["passage vote of 3 seeds"] = pct(m0); o["vote unknown"] = unk
o["vote - mean seed"] = ci(m0 - ei.mean(0), g); o["any seed right (oracle)"] = ci(ei.any(0), g)
o["by seeds with the same set"] = {int(c): [int((agree == c).sum()), pct(ei.mean(0)[agree == c])] for c in (1, 2, 3)}
o["AUC of seed disagreement for seed 0 error"] = auc(1 - J, ei[0] == 0, g)
q0 = [frozenset(r26[0]["picks"]["q_only"][i][:kk[i]]) for i in range(N)]
ja = np.array([len(a[0] & b) / len(a[0] | b) for a, b in zip(sets, q0)])
o["AUC of one-shot vs iterative disagreement, seed 0"] = auc(1 - ja, ei[0] == 0, g)
o["oracle choice between one-shot and iterative, seed 0"] = [pct(ei[0]), pct(r26[0]["q_only"]), pct(np.maximum(ei[0], r26[0]["q_only"]))]
o["oracle one-shot, iterative, answers, seed 0"] = pct(np.max([r26[0][c] for c in ("q_only", "e_iter", "e_bridge")], 0))
b = np.array([ja, kk]).T
for key, v in o.items(): print("  ", key, v)
for h in (3, 4):
    w = [(s, i) for s in range(3) for i in range(N) if kk[i] == h and gold[i] is not None and not ei[s, i]]
    fw = Counter(next(t for t, z in enumerate(P[i][s]) if z not in gold[i]) + 1 for s, i in w); nw = Counter(sum(z not in gold[i] for z in P[i][s]) for s, i in w)
    o[f"failures with known gold, {h} hops: first wrong pick"] = dict(n=len(w), first_wrong=dict(sorted(fw.items())), wrong_picks=dict(sorted(nw.items())))
    print("  ", h, "hops, e_iter failures whose gold is known", len(w), "of", int((ei[:, kk == h] == 0).sum()), "first wrong pick at", dict(sorted(fw.items())), "number wrong", dict(sorted(nw.items())))

print("== D. exp25 one-step accuracy at later hops (question-step means, 3 seeds)")
for c in ("q_only", "q_bridge", "e_only", "e_bridge", "e_gold"):
    o = {h: pct([v for r in D["r25"] for i, z in enumerate(r["hop"][c]) if kk[i] == h for v in z]) for h in (3, 4)}; out["D " + c] = o; print("  ", c, o)

print("== E. exp10 iterative selector (exp09), 1,273 questions of 2-3 supports, gold flags from exp34")
c34 = {r["id"]: r for r in C.lines(E / "exp34_repair_check/results/cases.jsonl")}
it, os_ = ({}, {})
for sp in ("holdout", "test"):
    for name, d in (("M1-iter", it), ("M1", os_)):
        for r in C.lines(E / f"exp10_adaptive_iterative/results/rank_{name}_{sp}.jsonl"): d[r["id"]] = r
ids = list(c34); g = C.linked(ids); K = np.array([c34[i]["k"] for i in ids]); fail = np.array(["picks" in c34[i] for i in ids])
firstw = np.array([c34[i]["wrong"].index(True) + 1 if "picks" in c34[i] else 0 for i in ids])
nwr = np.array([sum(c34[i]["wrong"]) if "picks" in c34[i] else 0 for i in ids])
for h in (2, 3):
    m = K == h; o = dict(n=int(m.sum()), exact=pct(~fail[m]), first_wrong_pick={t: pct(firstw[m] == t) for t in range(1, h + 1)}, wrong_count={t: pct(nwr[m] == t) for t in range(1, h + 1)})
    out[f"E {h} supports"] = o; print("  ", h, o)
sel = [it[i]["sel"] for i in ids]; kth = np.array([s[c - 1] for s, c in zip(sel, K)]); mn = np.array([min(s[:c]) for s, c in zip(sel, K)])
nx = np.array([s[c] for s, c in zip(sel, K)])
o = dict(last_pick_score=auc(-kth, fail, g), lowest_pick_score=auc(-mn, fail, g), next_pick_score_high=auc(nx, fail, g), drop_to_next_pick=auc(-(mn - nx), fail, g), number_of_supports=auc(K, fail, g))
J = np.array([len(set(it[i]["order"][:c]) & set(os_[i]["order"][:c])) / c for i, c in zip(ids, K)]); o["overlap with one-shot"] = auc(-J, fail, g)
for c in (2, 3): o[f"lowest_pick_score, {c} supports"] = auc(-mn[K == c], fail[K == c])
out["E detector AUC"] = o; print("   AUC for 'this exact set is wrong':", o)
drop = mn - nx; order = np.argsort(-drop); cov = {c: pct(~fail[order[: int(c * len(ids) / 100)]]) for c in (25, 50, 75, 100)}; out["E exact at coverage"] = cov; print("   exact set when answering only the x% with the largest drop:", cov)
ts = np.array([c34[i]["split"] == "test" for i in ids])
o = {"AUC drop, test split": auc(-drop[ts], fail[ts]), "AUC drop, holdout": auc(-drop[~ts], fail[~ts]), "AUC drop, 2 supports": auc(-drop[K == 2], fail[K == 2]), "AUC drop, 3 supports": auc(-drop[K == 3], fail[K == 3])}
out["E detector splits"] = o; print("  ", o)
# expand to k+1 picks, then drop one of the k: what is known from the flags
fr = np.array([i in c34 and "picks" in c34[i] and not c34[i]["wrong"][0] and "recovered" not in c34[i] for i in ids])   # first right, k+1 picks complete the set
low_is_wrong = np.array([bool(fr[j]) and c34[i]["wrong"][int(np.argmin(sel[j][:K[j]]))] for j, i in enumerate(ids)])
o = {"failures with a right first pick that one extra pick completes (points)": ci(fr, g), "of these, the lowest-scored pick is the wrong one": pct(low_is_wrong[fr])}
best = max(np.unique(np.round(drop, 2)), key=lambda t: (low_is_wrong & (drop < t))[~ts].sum() - (~fail & (drop < t))[~ts].sum())
sw = drop < best; gain = (low_is_wrong & sw).astype(float) - (~fail & sw)
o["swap lowest pick for pick k+1 when drop < t, t chosen on holdout"] = dict(t=float(best), holdout_gain=pct(gain[~ts]), test_gain=ci(gain[ts], np.unique(g[ts], return_inverse=True)[1]), always_swap=pct(low_is_wrong.astype(float) - ~fail))
out["E expand then drop"] = o; print("  ", o)
lo = hi = 0; fixl = []
for i, c, f in zip(ids, K, fail):
    a, b = set(it[i]["order"][:c]), set(os_[i]["order"][:c])
    if not f: r = [int(a == b)] * 2
    else:
        bad = {p for p, w in zip(c34[i]["picks"], c34[i]["wrong"]) if w}; good = a - bad
        r = [0, int(not (b & bad) and good <= b)]
    lo += r[0]; hi += r[1]; fixl.append(r[1] if f else 0)
out["E one-shot"] = dict(exact_between=[round(100 * lo / len(ids), 1), round(100 * hi / len(ids), 1)], iterative=pct(~fail), oracle_choice_at_most=round(pct(~fail) + 100 * np.mean(fixl), 1))
print("  ", out["E one-shot"])
fin = [r for r in c34.values() if "picks" in r and r["k"] == 2 and "recovered" in r]
out["E repair"] = dict(cases=sum("recovered" in r for r in c34.values()), second_choice_is_support=sum(bool(r.get("first_new_ok")) for r in c34.values()), recovered=sum(bool(r.get("recovered")) for r in c34.values()))
print("  ", out["E repair"])
q = json.load(open(E / "exp33_recovery_room/results.json")); print("   exp33 saved", {s: q.get(s, {}).get("all", q.get(s)) for s in ("b_eval",)})
(HERE / "checks.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
