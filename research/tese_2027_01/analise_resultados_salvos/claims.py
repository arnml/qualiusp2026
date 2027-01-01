"""Recompute the headline differences from saved per-question outcomes.  python3 -I -B claims.py REPO
EXPLORATORY: this family and the seed-level intervals were chosen on 2027-01-01, after the results were known.
d = per-question difference averaged over the 3 seeds. 95% percentile bootstrap over linked groups (20,000 draws).
p = two-sided sign flip of whole groups (100,000 draws). Holm over every row marked F."""
import json, sys
from pathlib import Path
import numpy as np

E = Path(sys.argv[1]) / "experiments"
HERE = Path(__file__).resolve().parent
ARCHS = ("hotpot_minilm6", "minilm6", "minilm12", "tinybert", "electra")
DRAWS, FLIPS = 20000, 100000
lines = lambda p: [json.loads(x) for x in open(p, encoding="utf8") if x.strip()]


def linked(ids):
    """Group index per id: ids that share a subquestion id, directly or through others."""
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for i in ids:
        s = i.split("__")[1].split("_")
        for z in s[1:]:
            parent[find(z)] = find(s[0])
    return np.unique([find(i.split("__")[1].split("_")[0]) for i in ids], return_inverse=True)[1]


def merge(g, ids):
    """Coarsest of the registered groups and the id links."""
    a = {}
    def find(x):
        a.setdefault(x, x)
        while a[x] != x: x = a[x]
        return x
    for u, v in zip(g, linked(ids)): a[find(("g", int(u)))] = find(("i", int(v)))
    return np.unique([str(find(("g", int(u)))) for u in g], return_inverse=True)[1]


def boot(x, g, w):
    """x: questions x columns, w: group draws -> draws x columns of means"""
    n = g.max() + 1
    s = np.stack([np.bincount(g, c, n) for c in x.T], 1)
    return s[w].sum(1) / np.bincount(g, minlength=n)[w].sum(1)[:, None]


def flip_p(d, g, rng, one_sided=False):
    s = np.bincount(g, d); obs = s.sum(); hit = 0
    for _ in range(20):
        t = rng.choice((-1.0, 1.0), (FLIPS // 20, len(s))) @ s
        hit += ((t >= obs - 1e-9) if one_sided else (abs(t) >= abs(obs) - 1e-9)).sum()
    return (hit + 1) / (FLIPS + 1)


def contrast(d, g, rng):
    """d: seeds x questions"""
    d = np.asarray(d, float); S = len(d); n = g.max() + 1
    w = rng.integers(0, n, (DRAWS, n))
    b = boot(d.T, g, w)                                   # draws x seeds, same questions for every seed
    one = b.mean(1)
    pick = rng.integers(0, S, (DRAWS, S))                  # crossed two-level bootstrap
    two = np.take_along_axis(b, pick, 1).mean(1)
    seeds = d.mean(1); sd = seeds.std(ddof=1) if S > 1 else None
    q = lambda v: (100 * np.percentile(v, [2.5, 97.5])).round(2).tolist()
    r = dict(n=d.shape[1], groups=int(n), diff=round(100 * d.mean(), 2), ci=q(one), se_groups=round(100 * one.std(), 2),
             p=flip_p(d.mean(0), g, rng), by_seed=(100 * seeds).round(2).tolist())
    if S > 1:
        # 3 seeds bootstrapped understate seed variance by 2/3; the added-variance interval uses s^2/S in full
        se = np.hypot(one.std(), sd / np.sqrt(S))
        df = se ** 4 / ((sd ** 2 / S) ** 2 / (S - 1) + one.std() ** 4 / (n - 1))  # Satterthwaite
        t = t975(df)
        r.update(seed_sd=round(100 * sd, 2), ci_two_level=q(two),
                 ci_seed_added=[round(float(100 * (d.mean() + z * t * se)), 2) for z in (-1, 1)], df=round(df, 1))
    return r


def t975(df):
    """97.5% t quantile by numerical integration (numpy only)"""
    x = np.linspace(0, 60, 600001); f = (1 + x * x / df) ** (-(df + 1) / 2)
    c = np.cumsum(f); tail = (x[-1] * f[-1] / df) / (x[1])   # power-law tail beyond 60
    return float(x[np.searchsorted(c / (c[-1] + tail), 0.95)])


def holm(ps):
    o = np.argsort(ps); m = len(ps); out = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, (m - i) * ps[j]); out[j] = min(1, run)
    return out


def load():
    D = {}
    t = json.load(open(E / "exp31_retained_gain/allocation.json"))["test"]
    ids = [i for i, _ in t]; hops = np.array([int(i[0]) for i in ids])
    D["ids31"], D["g31"], D["k31"] = ids, merge([g for _, g in t], ids), hops
    R = {}
    for a in ARCHS:
        for s in range(3):
            for r in lines(E / f"exp31_retained_gain/results/raw_{a}_s{s}.jsonl"):
                for k in ("iterative", "oneshot"):
                    R[a, s, r["model"], k] = np.array(r[k])
            for m in ("direct16", "continued", "direct16_question", "question_only"):
                r = lines(E / f"exp32_direct_lowrank/results/raw_{a}_s{s}_{m}.jsonl")[0]
                for k in ("iterative", "oneshot"):
                    if k in r: R[a, s, "new_" + m, k] = np.array(r[k])
    D["R"] = R
    D["x31"] = lambda a, m, k="iterative": np.stack([R[a, s, m, k] <= hops for s in range(3)]).astype(float)
    t = json.load(open(E / "exp25_oracle_bridge/results/allocation.json"))
    D["ids25"] = [i for i, _ in t]; D["g25"] = merge([g for _, g in t], D["ids25"])
    D["r25"] = lines(E / "exp25_oracle_bridge/results/raw.jsonl"); D["r26"] = lines(E / "exp26_answer_control/results/raw.jsonl")
    D["r27"] = [json.load(open(E / f"exp27_null_residual/results/raw_s{s}.json")) for s in range(3)]
    return D


def main():
    D = load(); rng = np.random.default_rng(2027); x = D["x31"]; rows = []
    def add(name, d, g, family=True, margin=None):
        r = dict(name=name, family=family, **contrast(d, g, rng))
        if margin is not None:                               # H0: difference <= -margin
            r["p_noninferior_3pt"] = flip_p(np.mean(d, 0) + margin, g, rng, True)
        rows.append(r)
    for a in ARCHS:
        add(f"exp31 iterative full - one-shot, {a}", x(a, "evidence") - x(a, "question_only", "oneshot"), D["g31"])
    e6 = lambda c: np.array([r[c] for r in D["r26"]], float)
    add("exp26 own earlier picks (e_iter) - one-shot (q_only)", e6("e_iter") - e6("q_only"), D["g25"])
    for a in ARCHS: add(f"exp31 rank-16 graft - full, {a}", x(a, "rank16") - x(a, "evidence"), D["g31"], margin=.03)
    for a in ARCHS: add(f"exp32 direct16 - full, {a}", x(a, "new_direct16") - x(a, "evidence"), D["g31"], margin=.03)
    for a in ARCHS: add(f"exp32 direct16 - continued, {a}", x(a, "new_direct16") - x(a, "new_continued"), D["g31"], margin=.03)
    add("exp26 gold answers (e_bridge) - no answer (e_only)", e6("e_bridge") - e6("e_only"), D["g25"])
    add("exp26 gold answers (e_bridge) - iteration (e_iter)", e6("e_bridge") - e6("e_iter"), D["g25"])
    e7 = lambda c: np.array([r["exact"][c] for r in D["r27"]], float)
    for c in ("q_only", "rule", "concat", "residual_nopenalty"):
        add(f"exp27 residual - {c}", e7("residual") - e7(c), D["g25"])
    # exp34: one selector, one seed
    c34 = lines(E / "exp34_repair_check/results/cases.jsonl"); ids = [r["id"] for r in c34]; g = linked(ids)
    rec = np.array([float(r.get("recovered", False)) for r in c34])
    add("exp34 repair gain (labels name the pick) - 5-point mark", [rec - .05], g)
    sp = [r for r in c34 if r.get("auc") is not None]
    def pos(w):
        v = [float(i > j) for i, a in enumerate(w) if a for j, b in enumerate(w) if not b]; return np.mean(v)
    add("exp34 AUC leave-one-out score - AUC position only", [np.array([r["auc"] - pos(r["wrong"]) for r in sp])], linked([r["id"] for r in sp]))
    # outside the family
    add("exp34 repair gain itself (cannot be negative)", [rec], g, False)
    for a, b in (("concat", "e_iter"), ("residual_nopenalty", "concat"), ("concat", "concat_wrong")): add(f"exp27 {a} - {b}", e7(a) - e7(b), D["g25"], False)
    for a in ARCHS: add(f"exp32 continued - full, {a}", x(a, "new_continued") - x(a, "evidence"), D["g31"], False)
    # exact set and recall@5 re-read from exp21 and exp23
    for exp in ("exp21_benefit_by_rank", "exp23_graft_four_hop"):
        raw = {(r["model"], r["seed"]): r for r in lines(E / f"{exp}/results/raw.jsonl")}
        al = json.load(open(E / exp / "allocation.json")); al = al["test"] if isinstance(al, dict) else al
        ids = [v[0] for v in al]; k = np.array([int(i[0]) for i in ids]); g = merge([v[1] for v in al], ids)
        ev = "evidence" if ("evidence", 0) in raw else next(m for m, _ in raw if m.startswith("full") or "evid" in m)
        for lab, cut in (("exact set", k), ("recall@5", 5)):
            d = [(np.array(raw[ev, s]["iterative"]) <= cut).astype(float) - (np.array(raw["question_only", s]["oneshot"]) <= cut) for s in range(3)]
            add(f"{exp[:5]} iterative full - one-shot, {lab}", d, g, False)
    F = [r for r in rows if r["family"]]
    for r, p in zip(F, holm(np.array([r["p"] for r in F]))): r["p_holm"] = float(p)
    (HERE / "claims.json").write_text(json.dumps(rows, indent=1) + "\n")
    print("family size", len(F))
    for r in rows:
        print(f"{r['name'][:62]:62s} n{r['n']} g{r['groups']} {r['diff']:+6.2f} {r['ci']} p={r['p']:.5f} holm={r.get('p_holm', float('nan')):.4f} "
              f"seeds {r['by_seed']} two {r.get('ci_two_level')} add {r.get('ci_seed_added')} NI {r.get('p_noninferior_3pt')}")


if __name__ == "__main__":
    main()
