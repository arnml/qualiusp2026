"""Minimum detectable difference between two trained selectors.  python3 -I -B power.py REPO      EXPLORATORY planning.
For each saved pair of different trained arms: d[s,q] in {-1,0,1}. Split the variance of d into
  sq2 = question part shared by seeds, se2 = question x seed part, rho = within-group correlation of the seed mean,
  st2 = extra variance of the whole-run difference between seeds (beyond se2 sampling).
SE^2(N, S) = (sq2 + se2/S) * deff(N)/N + st2/S,  deff from the real group sizes of the target set.
MDE = (z(1-.05/3/2) + z(.8)) * SE : Holm's hardest step with 3 comparisons."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import claims as C

E = C.E; HERE = C.HERE; rng = np.random.default_rng(35)
ZA, ZB = 2.3940, 0.8416
D = C.load(); x = D["x31"]
e7 = lambda c: np.array([r["exact"][c] for r in D["r27"]], float)
pairs = []
for a in C.ARCHS:
    pairs += [(f"direct16-continued {a}", x(a, "new_direct16") - x(a, "new_continued"), D["g31"]),
              (f"direct16-full {a}", x(a, "new_direct16") - x(a, "evidence"), D["g31"]),
              (f"continued-full {a}", x(a, "new_continued") - x(a, "evidence"), D["g31"])]
for a, b in (("concat", "e_iter"), ("concat", "concat_wrong"), ("residual_nopenalty", "concat"), ("residual_nopenalty", "concat_wrong"), ("residual_nopenalty", "e_iter")):
    pairs.append((f"exp27 {a}-{b}", e7(a) - e7(b), D["g25"]))


def icc(d, g):
    n = np.bincount(g); k, N = len(n), len(d); m = np.bincount(g, d) / n
    msb = (n * (m - d.mean()) ** 2).sum() / (k - 1); msw = ((d - m[g]) ** 2).sum() / (N - k)
    n0 = (N - (n ** 2).sum() / N) / (k - 1)
    return max(0, (msb - msw) / (msb + (n0 - 1) * msw))


rows = []
for name, d, g in pairs:
    S, N = d.shape
    c = np.cov(d); se2 = np.trace(c) / S - (c.sum() - np.trace(c)) / (S * (S - 1)); sq2 = (c.sum() - np.trace(c)) / (S * (S - 1))
    rows.append(dict(pair=name, sq2=sq2, se2=se2, icc=icc(d.mean(0), g), var_seed_means=d.mean(1).var(ddof=1), noise=se2 / N,
                     sd3=float(d.mean(0).std(ddof=1)), changed=float((d != 0).mean()), by_seed=(100 * d.mean(1)).round(2).tolist()))
    r = rows[-1]
    print(f"{name:38s} sd(3-seed mean) {r['sd3']:.3f} sd(one seed) {np.sqrt(sq2 + se2):.3f} changed {r['changed']:.3f} icc {r['icc']:.3f} seed sd {100*np.sqrt(r['var_seed_means']):.2f} (question noise alone {100*np.sqrt(r['noise']):.2f})")

ho = json.load(open(E / "exp35_fair_tuning/heldout.json"))["heldout"]
dev = {i for i, _ in ho}
for f in ("exp08_musique", "exp13_cascade", "exp14_benefit_router"):
    for k, v in json.load(open(E / f / "split_ids.json")).items():
        if "dev" in k or k == "test": dev |= set(v)
dev = sorted(dev); assert len(dev) == 2417
sets = {"718 (exp31)": D["g31"], "1037 (exp35)": C.merge([g for _, g in ho], [i for i, _ in ho]), "1156 (exp25)": D["g25"], "2417 (dev)": C.linked(dev)}
out = dict(pairs=rows, mde={})
for label, pick in (("two-hop, exp32 small models", [r for r in rows if "-" in r["pair"] and "exp27" not in r["pair"] and "electra" not in r["pair"] and "direct16" in r["pair"]]),
                    ("3-4 hops, exp27", [r for r in rows if "exp27" in r["pair"]])):
    m = lambda k: float(np.mean([r[k] for r in pick])); sq2, se2, rho = m("sq2"), m("se2"), m("icc")
    st2 = max(0, float(np.mean([r["var_seed_means"] - r["noise"] for r in pick])))
    print(f"\n{label}: sq2 {sq2:.4f} se2 {se2:.4f} icc {rho:.3f} extra seed sd {100*np.sqrt(st2):.2f} points; total seed sd {100*np.sqrt(m('var_seed_means')):.2f}")
    for sn, g in sets.items():
        n = np.bincount(g); N = n.sum(); deff = 1 + ((n ** 2).sum() / N - 1) * rho; cells = []
        for S in (1, 3, 5, 10):
            fixed = (sq2 + se2 / S) * deff / N; tot = fixed + st2 / S
            cells.append((S, round(100 * (ZA + ZB) * np.sqrt(fixed), 1), round(100 * (ZA + ZB) * np.sqrt(tot), 1)))
        out["mde"][f"{label} | {sn}"] = dict(groups=len(n), largest=int(n.max()), deff=deff, cells=cells)
        print(f"  {sn:14s} groups {len(n):4d} largest {n.max():3d} deff {deff:.2f}  (seeds, MDE fixed seeds, MDE new seeds): {cells}")

# exp35's pass rule: lead >= 1.5 points in at least 3 of 4 models, no interval needed. Errors of the 4 leads from exp32, rescaled to 1,037 questions.
sm = C.ARCHS[:4]; d = np.stack([(x(a, "new_direct16") - x(a, "new_continued")).mean(0) for a in sm], 1); g = D["g31"]; n = g.max() + 1
b = C.boot(d, g, rng.integers(0, n, (20000, n))); b = (b - d.mean(0)) * np.sqrt(718 / 1037)
st = np.sqrt(max(0, np.mean([r["var_seed_means"] - r["noise"] for r in rows if "direct16-cont" in r["pair"] and "electra" not in r["pair"]])) / 3)
b2 = b + rng.normal(0, st, b.shape)
print("\nexp35 rule: true lead -> P(pass), P(fail)")
out["exp35_rule"] = {}
for t in (0, .005, .01, .015, .02, .025, .03, .04):
    k = (b2 + t >= .015).sum(1); out["exp35_rule"][str(t)] = [float((k >= 3).mean()), float((k <= 2).mean())]
    print(f"  {100*t:.1f}: {(k >= 3).mean():.3f} {(k <= 2).mean():.3f}")
print("SE of each lead at 1,037:", (100 * b2.std(0)).round(2), "correlation between models", np.corrcoef(b.T).round(2)[0])

# check of the normal formula: resample groups of saved centred differences, direct16-continued minilm6, add a true effect = MDE
d1 = (x("minilm6", "new_direct16") - x("minilm6", "new_continued")).mean(0); se = C.boot(d1[:, None], D["g31"], rng.integers(0, n, (20000, n))).std()
eff = (ZA + ZB) * se; hit = 0
for _ in range(1000):
    w = rng.integers(0, n, n); s = np.bincount(g, d1 - d1.mean(), n)[w] + eff * np.bincount(g)[w]; z = np.bincount(g)[w]
    m = s.sum() / z.sum(); v = np.sqrt(((s - m * z) ** 2).sum()) / z.sum(); hit += abs(m / v) > ZA
print("simulated power at the formula's MDE", round(100 * eff, 2), "points:", hit / 1000); out["simulated_power"] = hit / 1000
(HERE / "power.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
