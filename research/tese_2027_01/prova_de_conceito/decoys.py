"""Independent re-count of the decoy slice (exploratory; the definition was chosen after seeing results).

A question is "decoy" when every bridge answer of its chain also appears (as a word sequence) in some passage that is not
a support; "clean" when none does; the rest are "mixed".

    python3 -I -B decoys.py <HippoRAG reproduce/dataset> <qualiusp2026 clone>
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ns", HERE / "neural_stack.py")
ns = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ns)

rows = ns.load(Path(sys.argv[2]))
records = {r["id"]: r for r in json.loads((Path(sys.argv[1]) / "musique.json").read_text(encoding="utf8"))}
z = np.load(HERE / "hits_neural_stack.npz")
assert len(rows) == len(z["k"])
g = ns.linked(rows)
flat = lambda s: " " + " ".join(re.findall(r"\w+", s.lower())) + " "
kind = []
for r in rows:
    rec = records[r["id"]]
    steps = rec["question_decomposition"]
    others = [flat(p["title"] + " " + p["paragraph_text"]) for p in rec["paragraphs"] if not p["is_supporting"]]
    used = sorted({int(n) - 1 for s in steps for n in re.findall(r"#(\d+)", s["question"])})
    seen = [any(flat(steps[i]["answer"]) in text for text in others) for i in used]
    kind.append("none" if not used else "decoy" if all(seen) else "clean" if not any(seen) else "mixed")
kind, k = np.array(kind), np.array([len(r["gold"]) for r in rows])
out = {"counts": {str(a): int(b) for a, b in zip(*np.unique(kind, return_counts=True))}}
gain = {m: z[m] - z["oneshot"] for m in ("iterative", "chain")}
for name, q in [("decoy", kind == "decoy"), ("not_decoy", kind != "decoy"), ("clean", kind == "clean")] + \
        [(f"k{h}_{t}", (k == h) & (kind == t)) for h in (2, 3, 4) for t in ("decoy", "clean")]:
    out[name] = dict(n=int(q.sum()), **{m: round(100 * float(z[m][q].mean()), 1) for m in ("oneshot", "iterative", "chain")} if q.any() else {})
    if q.sum() > 20:
        out[name]["iterative_minus_oneshot"] = ns.compare(z["iterative"][q], z["oneshot"][q], g[q])
        out[name]["chain_minus_iterative"] = ns.compare(z["chain"][q], z["iterative"][q], g[q])
(HERE / "decoys.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out))
