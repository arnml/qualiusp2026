"""Reading of exp39 from its saved files, written independently from PROTOCOL.md. Runs no model, changes nothing.

usage: python read_exp39.py RESULTS_DIR [labels.jsonl]

RESULTS_DIR holds raw.jsonl and design.json (and run.json, replay.json, results.json when the run wrote them).
Part 1 applies the registered marks and compares with results.json. Part 2 is the exploratory reading of READING_PLAN.md.
Writes reading.json beside this script's working directory."""
import hashlib, json, sys
from pathlib import Path
import numpy as np

folder = Path(sys.argv[1])
labels_file = sys.argv[2] if len(sys.argv) > 2 else None
load = lambda n: json.loads((folder / n).read_bytes()) if (folder / n).exists() else None
design, meta, replay, theirs = load("design.json"), load("run.json"), load("replay.json"), load("results.json")
raw = {(z["arm"], z["selector"], z["seed"]): z for z in map(json.loads, (folder / "raw.jsonl").read_text().splitlines())}
new, guard = design["decoy"], design["guard"]
SEEDS, MARKED, SEL = (0, 1, 2, 3, 4), ("random", "decoy", "hard"), ("iterative", "oneshot")
CONDS = ("original", "rename_all", "rename_decoys", "rename_supports")

checks = {}
missing = [k for k in ((a, m, s) for a in MARKED for m in SEL for s in SEEDS) if k not in raw]
checks["all 30 marked fits present"] = not missing
checks["744 decoy and 1318 guard questions"] = (len(new), len(guard)) == (744, 1318)
checks["not a smoke run"] = bool(meta) and not meta["smoke"]
checks["saved checkpoint gives exp38's picks (replay)"] = bool(replay) and replay["valid"]
checks["file hashes equal run.json"] = bool(meta) and all(
    hashlib.sha256((folder / n).read_bytes()).hexdigest() == h for n, h in meta["sha256"].items())
if missing:
    print("INCOMPLETE, no mark. Missing:", missing)
    sys.exit(1)
ARMS = MARKED + (("all",) if all(("all", m, s) in raw for m in SEL for s in SEEDS) else ())

def exact(arm, sel, cohort, cond="original", field="picks"):
    qs = new if cohort == "decoy" else guard
    return np.array([[set(raw[arm, sel, s][cohort][field][cond][i][:len(q["chain"])]) == set(q["chain"])
                      for i, q in enumerate(qs)] for s in SEEDS], float)

def interval(d, g):  # groups and seed indices resampled separately, bootstrap seed 39, 10,000 draws
    d = np.atleast_2d(d)
    u, g = np.unique(g, return_inverse=True)
    ns = d.shape[0]
    sums = np.stack([np.bincount(g, row, len(u)) for row in d], 1)
    size = np.bincount(g, minlength=len(u)).astype(float)
    rg, rs, out = np.random.default_rng(39), np.random.default_rng([39, 1]), []
    for _ in range(10):
        c = np.stack([np.bincount(p, minlength=len(u)) for p in rg.integers(0, len(u), (1000, len(u)))]).astype(float)
        w = np.stack([np.bincount(p, minlength=ns) for p in rs.integers(0, ns, (1000, ns))]).astype(float)
        out.append(((c @ sums) * w).sum(1) / (ns * (c @ size)))
    return dict(mean=float(d.mean()), ci=[float(v) for v in np.percentile(np.concatenate(out), [2.5, 97.5])], n=d.shape[1])

col = lambda qs, k: np.array([q[k] for q in qs])
E = {a: exact(a, "iterative", "decoy") for a in ARMS}
G = {a: exact(a, "iterative", "guard") for a in ARMS}
result = dict(checks=checks, primary={})

# ---- part 1: the registered marks
for key in ("group", "whole_file_group"):
    gain = interval(E["decoy"] - E["hard"], col(new, key))
    over = interval(E["decoy"] - E["random"], col(new, key))
    gd = interval(G["decoy"] - G["random"], col(guard, key))
    gains = gain["mean"] >= 0.03 and gain["ci"][0] > 0 and over["ci"][0] > 0
    rows = dict(supported=gains and gd["ci"][0] > -0.02, rejected=gain["ci"][1] < 0.03, trade=gains and gd["ci"][1] < 0)
    decision = next((k for k in ("supported", "rejected", "trade") if rows[k]), "inconclusive")  # order of the run's code
    result["primary"][key] = dict(decoy_minus_hard=gain, decoy_minus_random=over, guard_decoy_minus_random=gd,
                                  table_rows_that_hold=[k for k, v in rows.items() if v], decision=decision)
both = {v["decision"] for v in result["primary"].values()}
result["decision"] = both.pop() if len(both) == 1 else "inconclusive"
if replay is not None and not replay["valid"]:
    result["decision"] = "void"
if theirs and "primary" in theirs:
    pairs = [(result["primary"][k][c], theirs["primary"][n][c]) for k, n in (("group", "linked_groups"), ("whole_file_group", "whole_file_groups"))
             for c in ("decoy_minus_hard", "decoy_minus_random", "guard_decoy_minus_random")]
    checks["same numbers as results.json"] = all(abs(a["mean"] - b["mean"]) < 1e-9 and np.allclose(a["ci"], b["ci"], atol=1e-9) for a, b in pairs)
    checks["same decision as results.json"] = result["decision"] == theirs["decision"]

# ---- registered description (amendment 2): by gold titles the question does not name
result["by_unnamed"] = {}
g_new, g_guard = col(new, "group"), col(guard, "group")
for name, qs, table, groups in (("decoy", new, E, g_new), ("guard", guard, G, g_guard)):
    count = col(qs, "unnamed")
    for k in sorted(set(count.tolist())):
        m = count == k
        result["by_unnamed"].setdefault(str(k), {})[name] = dict(
            n=int(m.sum()), exact_set={a: float(table[a][:, m].mean()) for a in ARMS},
            decoy_minus_hard=interval((table["decoy"] - table["hard"])[:, m], groups[m]),
            decoy_minus_random=interval((table["decoy"] - table["random"])[:, m], groups[m]))

# ---- part 2: exploratory, READING_PLAN.md
if labels_file:
    lab = {(l["id"], l["decoy"]): l for l in map(json.loads, open(labels_file))}
    assert set(lab) == {(q["id"], k) for q in new for k in q["decoys"]}, "the labels are for other questions or decoys"
    anyS = np.array([any(lab[q["id"], k]["label"] == "S" for k in q["decoys"]) for q in new])
    x = result["exploratory"] = dict(questions_with_a_usable_decoy=int(anyS.sum()))
    for name, m in (("no_usable_decoy", ~anyS), ("with_usable_decoy", anyS)):
        x[name] = dict(n=int(m.sum()), exact_set={a: float(E[a][:, m].mean()) for a in ARMS},
                       **{f"decoy_minus_{b}": interval((E["decoy"] - E[b])[:, m], g_new[m]) for b in ARMS if b != "decoy"})
    def accepted(q):  # a usable decoy may stand in for the gold passage of a step it answers
        sets = [frozenset(q["chain"])]
        for t, gold in enumerate(q["chain"]):
            subs = [k for k in q["decoys"] if lab[q["id"], k]["label"] == "S" and t + 1 in lab[q["id"], k]["steps"]]
            sets += [s - {gold} | {k} for s in list(sets) for k in subs if gold in s and k not in s]
        return set(sets)
    ok = [accepted(q) for q in new]
    picks = lambda a, s: [frozenset(raw[a, "iterative", s]["decoy"]["picks"]["original"][i][:len(q["chain"])]) for i, q in enumerate(new)]
    L = {a: np.array([[p in ok[i] for i, p in enumerate(picks(a, s))] for s in SEEDS], float) for a in ARMS}
    x["lenient"] = dict(exact_set={a: float(L[a].mean()) for a in ARMS},
                        **{f"decoy_minus_{b}": interval(L["decoy"] - L[b], g_new) for b in ARMS if b != "decoy"})
    share = {}
    for kind, letter in (("picks_a_usable_decoy", "S"), ("picks_a_not_usable_decoy", "N")):
        T = {a: np.array([[any(k in p and lab[q["id"], k]["label"] == letter for k in q["decoys"]) for q, p in zip(new, picks(a, s))]
                          for s in SEEDS], float) for a in ARMS}
        share[kind] = dict(share={a: float(T[a].mean()) for a in ARMS},
                           **{f"decoy_minus_{b}": interval(T["decoy"] - T[b], g_new) for b in ARMS if b != "decoy"})
    x["decoy_picks_by_label"] = share

Path("reading.json").write_text(json.dumps(result, indent=1) + "\n")
p = lambda v: f"{100 * v['mean']:+.1f} [{100 * v['ci'][0]:+.1f}, {100 * v['ci'][1]:+.1f}]"
print("CHECKS"); [print(f"  [{'x' if v else ' '}] {k}") for k, v in checks.items()]
print("DECISION:", result["decision"])
for k, v in result["primary"].items():
    print(f"  {k}: decoy-hard {p(v['decoy_minus_hard'])} | decoy-random {p(v['decoy_minus_random'])} | guard {p(v['guard_decoy_minus_random'])}"
          f" | rows that hold: {v['table_rows_that_hold']}")
if "exploratory" in result:
    x = result["exploratory"]
    for k in ("no_usable_decoy", "with_usable_decoy", "lenient"):
        print(f"  {k}: " + " ".join(f"{a} {100 * x[k]['exact_set'][a]:.1f}" for a in ARMS) + f" | decoy-hard {p(x[k]['decoy_minus_hard'])}")
    for k, v in x["decoy_picks_by_label"].items():
        print(f"  {k}: " + " ".join(f"{a} {100 * v['share'][a]:.1f}" for a in ARMS))
