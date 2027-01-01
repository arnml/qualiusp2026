"""The closest published recipe, applied to the saved one-shot scores (exploratory).

Evidence Graph Reranking (SSRN 7703822) as read from its methodology file: greedy picks by
    0.4 * normalised cross-encoder score + 0.5 * [title mentioned by a picked passage] + 0.2 * [title in the question].
The authors' methodology file says the relevance score is min-max scaled within the question; a logistic squash is also reported.
Its scorer is an off-the-shelf MiniLM; ours is the project's fitted one-shot MiniLM, so this is not a replication.

    python3 -I -B egr.py <HippoRAG reproduce/dataset> <qualiusp2026 clone>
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
flat = lambda s: " " + " ".join(re.findall(r"\w+", s.lower())) + " "
g = ns.linked(rows)
k = np.array([len(r["gold"]) for r in rows])


def picks(r, norm, mention=0.5, question=0.2):
    titles = [flat(re.sub(r"\(.*?\)", "", t)) for t, _ in r["c"]]
    texts = [flat(p) for _, p in r["c"]]
    s = r["neural"]
    s = (s - s.min()) / (s.max() - s.min() + 1e-9) if norm == "minmax" else 1 / (1 + np.exp(-s))
    base = 0.4 * s + question * np.array([t.strip() != "" and t in flat(r["q"]) for t in titles])
    chosen = []
    for _ in r["gold"]:
        named = np.array([any(titles[j].strip() and titles[j] in texts[i] for i in chosen) for j in range(len(titles))])
        score = base + mention * named
        score[chosen] = -np.inf
        chosen.append(int(np.argmax(score)))
    return set(chosen) == set(r["gold"])


z = np.load(HERE / "hits_neural_stack.npz")
out = {}
for norm in ("minmax", "logistic"):
    v = np.array([picks(r, norm) for r in rows], float)
    out[norm] = dict(exact=round(100 * float(v.mean()), 1),
                     by_k={f"k{h}": round(100 * float(v[k == h].mean()), 1) for h in (2, 3, 4)},
                     minus_oneshot=ns.compare(v, z["oneshot"], g), minus_iterative=ns.compare(v, z["iterative"], g),
                     chain_minus_this=ns.compare(z["chain"], v, g))
(HERE / "egr.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out))
