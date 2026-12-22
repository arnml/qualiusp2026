"""Exploratory, 2026-12-22, after the registered result: can the bridge name alone explain exp18? No model is scored.

uv run --frozen python name_rule.py > results/name_rule.json   (the training release and A1 tokenizer in their usual places)
The rule is given the first answer. It prefers candidates whose title equals it, then candidates that contain it, and
breaks ties by IDF-weighted word overlap with the question. It has no fitted parameter.
"""
import contextlib
import json
import math
import sys
from collections import Counter

import numpy as np
from tokenizers import Tokenizer

from analyze import CONDITIONS, HERE, MODELS, N
from prepare import EXP, norm, prepare

TOK = EXP / "exp04_astra_edit/models/a1/tokenizer.json"
with contextlib.redirect_stdout(sys.stderr):
    sample, manifest = prepare(EXP / "exp08_musique/data/musique_ans_v1.0_train.jsonl", TOK)
assert manifest == json.loads((HERE / "manifest.json").read_bytes())
hits = json.loads((HERE / "results/hits.json").read_bytes())["hits"]
H = {m: np.unpackbits(np.frombuffer(bytes.fromhex(hits[m]), np.uint8))[: 6 * N].reshape(6, N).astype(int) for m in MODELS}

df, docs = Counter(), 0
for r in sample:
    for p in r["parts"]:
        docs += 1
        df.update(set(p["text"].split()))


def overlap(q, p):
    words = set(p.split())
    w = {x: math.log((docs + 1) / (df[x] + 1)) for x in words}
    return sum(w[x] for x in set(q.split()) & words) / math.sqrt(sum(w.values()) + 1)


tok, rule, target, other = Tokenizer.from_file(str(TOK)), [], [], []
for r in sample:
    q, text = norm(tok.decode(r["q"])), lambda k: r["parts"][k]["text"]
    has = {k: any(a in text(k) for a in r["first"]) for k in r["pool"]}
    title = {k: any(a == r["parts"][k]["title"] for a in r["first"]) for k in r["pool"]}
    rule.append(int(max(r["pool"], key=lambda k: (title[k], has[k], overlap(q, text(k)))) == r["j"]))
    target.append(has[r["j"]])
    other.append(any(v for k, v in has.items() if k != r["j"]))
rule, target, other = map(np.array, (rule, target, other))
rng = np.random.default_rng(18)


def est(x):
    b = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
    return dict(points=round(100 * x.mean(), 1), ci95=(100 * np.percentile(b, [2.5, 97.5])).round(1).tolist())


out = {}
for name, m in dict(all=np.ones(N, bool), name_only_in_target=target & ~other, name_also_elsewhere=target & other, name_not_in_target=~target).items():
    c, g, f = (H[k][:, m] for k in ("control", "graft", "full"))
    out[name] = dict(
        n=int(m.sum()), name_rule=round(100 * rule[m].mean(), 1),
        accuracy={k: dict(zip(CONDITIONS[:5], (100 * H[k][:5, m].mean(1)).round(1).tolist())) for k in MODELS},
        graft_correct_minus_rule=est(g[0] - rule[m]), graft_correct_minus_empty=est(g[0] - g[4]),
        graft_correct_minus_control_empty=est(g[0] - c[4]), full_correct_minus_control_empty=est(f[0] - c[4]),
        graft_minus_control_with_distractor=est(g[1] - c[1]))
print(json.dumps(out, indent=1))
