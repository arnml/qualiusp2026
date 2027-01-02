"""ADDENDUM.md: three exploratory checks of exp39. Runs no model.

usage: python read_exp39_extra.py RESULTS_DIR EXP38_RESULTS_DIR [musique_ans_v1.0_train.jsonl exp12_split_ids.json]"""
import json, sys
from pathlib import Path
import numpy as np
folder, old = Path(sys.argv[1]), Path(sys.argv[2])
design = json.loads((folder / "design.json").read_bytes())
raw = {(z["arm"], z["selector"], z["seed"]): z for z in map(json.loads, (folder / "raw.jsonl").read_text().splitlines())}
new, guard = design["decoy"], design["guard"]
CONDS = ("original", "rename_all", "rename_decoys", "rename_supports")

def exact(arm, sel, seeds, cohort="decoy", cond="original", field="picks"):
    qs = new if cohort == "decoy" else guard
    return np.array([[set(raw[arm, sel, s][cohort][field][cond][i][:len(q["chain"])]) == set(q["chain"])
                      for i, q in enumerate(qs)] for s in seeds], float)

def interval(d, g):  # as read_exp39.py
    u, g = np.unique(g, return_inverse=True)
    ns = d.shape[0]
    sums = np.stack([np.bincount(g, row, len(u)) for row in d], 1)
    size = np.bincount(g, minlength=len(u)).astype(float)
    rg, rs, out = np.random.default_rng(39), np.random.default_rng([39, 1]), []
    for _ in range(10):
        c = np.stack([np.bincount(p, minlength=len(u)) for p in rg.integers(0, len(u), (1000, len(u)))]).astype(float)
        w = np.stack([np.bincount(p, minlength=ns) for p in rs.integers(0, ns, (1000, ns))]).astype(float)
        out.append(((c @ sums) * w).sum(1) / (ns * (c @ size)))
    return dict(mean=float(d.mean()), ci=[float(v) for v in np.percentile(np.concatenate(out), [2.5, 97.5])])

def decide(seeds, key):
    g, gg = np.array([q[key] for q in new]), np.array([q[key] for q in guard])
    gain = interval(exact("decoy", "iterative", seeds) - exact("hard", "iterative", seeds), g)
    over = interval(exact("decoy", "iterative", seeds) - exact("random", "iterative", seeds), g)
    gd = interval(exact("decoy", "iterative", seeds, "guard") - exact("random", "iterative", seeds, "guard"), gg)
    gains = gain["mean"] >= 0.03 and gain["ci"][0] > 0 and over["ci"][0] > 0
    d = "supported" if gains and gd["ci"][0] > -0.02 else "rejected" if gain["ci"][1] < 0.03 else "trade" if gains and gd["ci"][1] < 0 else "inconclusive"
    return d, gain

result = {}
out = result["leave_one_seed_out"] = {}
for left in range(5):
    seeds = [s for s in range(5) if s != left]
    ds = {key: decide(seeds, key) for key in ("group", "whole_file_group")}
    both = {d for d, _ in ds.values()}
    out[str(left)] = dict(decision=both.pop() if len(both) == 1 else "inconclusive", decoy_minus_hard=ds["group"][1])

d38 = json.loads((old / "design.json").read_bytes())["new"]
saved = {(z["model"], z["seed"]): z for z in map(json.loads, (old / "raw.jsonl").read_text().splitlines())}
def old_cell(sel, cond, field):
    at = {q["id"]: i for i, q in enumerate(d38)}
    return float(np.mean([[set(saved[sel, s][field][cond][at[q["id"]]]) == set(q["chain"]) for q in new] for s in range(3)]))
cells = result["random_arm_beside_exp38"] = {}
for name, sel, field, old_field in (("iterative", "iterative", "picks", "picks"), ("first_step", "iterative", "first_step", "first_step"),
                                    ("oneshot", "oneshot", "picks", "picks")):
    cells[name] = {c: dict(exp39_random=float(exact("random", sel, (0, 1, 2), cond=c, field=field).mean()), exp38=old_cell(sel, c, old_field)) for c in CONDS}

if len(sys.argv) > 4:
    rows = {r["id"]: r for r in map(json.loads, open(sys.argv[3], encoding="utf8"))}
    pool = json.loads(Path(sys.argv[4]).read_bytes())["train"]
    fit = [rows[pool[i]] for i in sorted(np.random.default_rng(9).permutation(len(pool))[:1000])]
    text = lambda r: [f"{p['title'].strip()}. {p['paragraph_text'].strip()}" for p in sorted(r["paragraphs"], key=lambda p: p["idx"])]
    golds = lambda r: {f"{p['title'].strip()}. {p['paragraph_text'].strip()}" for p in r["paragraphs"] if p["is_supporting"]}
    shown = set().union(*map(golds, fit))
    for z in json.loads((folder / "manifest.json").read_bytes())["steps"]:
        ps = text(fit[z["question"]])
        shown |= {ps[i] for arm in ("random", "decoy", "hard") for i in z["negatives"][arm]}
    free = np.array([not any(text(rows[q["id"]])[i] in shown for i in q["chain"]) for q in new])
    g = np.array([q["group"] for q in new])[free]
    diff = (exact("decoy", "iterative", range(5)) - exact("hard", "iterative", range(5)))[:, free]
    result["no_support_in_any_marked_arm"] = dict(n=int(free.sum()), as_the_run_counts=int(sum(not q["support_in_training"] for q in new)),
                                                  decoy_minus_hard=interval(diff, g) if free.any() else None)
Path("reading_extra.json").write_text(json.dumps(result, indent=1) + "\n")
print(json.dumps(result, indent=1))
