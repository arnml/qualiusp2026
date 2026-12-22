"""Score every model once and save raw outcomes. No analysis here. Needs MODELS_DIR, A1_DIR, TRAIN, OUT.

python score.py start   scores the two models that need no fit, which also tests the longest batches before any fit
python score.py         scores everything else
"""
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp12_matched_control"))
from items import UNSEEN, check, test_items  # noqa: E402
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

spec = importlib.util.spec_from_file_location("exp19_score", HERE.parent / "exp19_evidence_controls/score.py")
sys.path.append(str(HERE.parent / "exp19_evidence_controls"))
base19 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base19)
from data import chain, paragraphs_of, query  # noqa: E402
from evaluate import lowrank, tagged  # noqa: E402

ARMS = ("ordinary", "name_sufficient", "role_contrast")
SEEDS, RANKS = (0, 1, 2, 3, 4), (1, 2, 4, 8, 16, 32)
SMOKE = bool(os.environ.get("SMOKE"))
PUBLIC = ("BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e")


def margins(scorer, items):
    """score(right person) - score(other person) for the four versions of each item"""
    s = scorer([(z["question"], [v[2]], b) for z in items for v in z["versions"] for b in z["bios"]])
    s = s.reshape(len(items), 4, 2)
    d = s[:, :, 0] - s[:, :, 1]
    d[:, 2:] *= -1
    return np.round(d, 4).tolist()


def top1(scorer, rows, steps, empty=False):
    triples, sizes, right = [], [], []
    for i, t, *_ in steps:
        r = rows[i]
        given = r["chain"][:t]
        pool = [j for j in range(20) if j not in given]
        triples += [(r["q"], [] if empty else [r["p"][k] for k in given], r["p"][j]) for j in pool]
        sizes.append(len(pool))
        right.append(pool.index(r["chain"][t]))
    s, k, out = scorer(triples), 0, []
    for n, g in zip(sizes, right):
        out.append(int(np.argmax(s[k : k + n]) == g))
        k += n
    return out


def main():
    out = Path(os.environ["OUT"])
    digest = check()
    items = test_items()
    steps = json.loads((HERE / "natural.json").read_bytes())
    recall_ids = [i for i, _ in json.loads((HERE.parent / "exp19_evidence_controls/allocation.json").read_bytes())["test"]]
    if SMOKE:
        items, steps, recall_ids = items[:2] + [z for z in items if z["pattern"] == "fronted"][:4], steps[:2], recall_ids[:2]
    want, rows = {s[0] for s in steps} | set(recall_ids), {}
    for line in open(os.environ["TRAIN"], encoding="utf8"):
        r = json.loads(line)
        if r["id"] in want:
            rows[r["id"]] = dict(q=r["question"], p=paragraphs_of(r)[1], chain=chain(r))
    assert set(rows) == want
    hard = [z for z in items if z["split"] == "test" and z["pattern"] in UNSEEN]
    recall_rows = [rows[i] for i in recall_ids]
    tok = AutoTokenizer.from_pretrained(os.environ["A1_DIR"])
    path = out / "raw.jsonl"
    stage, manifest = sys.argv[1:] == ["start"], hashlib.sha256((digest + json.dumps([steps, recall_ids])).encode()).hexdigest()
    model_sha = {}  # hash of the fitted files, so that a resumed run never mixes models

    def sha(tag):
        if tag not in model_sha:
            p = Path(os.environ["MODELS_DIR"]) / tag / "model/model.safetensors"
            model_sha[tag] = hashlib.sha256(p.read_bytes()).hexdigest()
        return model_sha[tag]

    def source(name, seed):
        """Files that determine a record."""
        if name in ("hotpot_start", "public_568M"):
            return name
        if SMOKE:
            return "smoke"
        return [sha(f"{t}_s{seed}") for t in ([name] if name in ARMS else ["name_sufficient", "role_contrast"])]

    def valid(z):
        """Existing records must come from the same inputs and models and be complete."""
        want = dict(margins=len(items), hard_margins=len(hard), natural=len(steps), natural_empty=len(steps), recall_worst=len(recall_ids))
        assert z["manifest"] == manifest and z["source"] == source(z["model"], z["seed"]), (z["model"], z["seed"], "other inputs")
        assert all(len(z[k]) == n for k, n in want.items() if z.get(k) is not None)
        return z["model"], z["seed"]

    done = {valid(z) for z in map(json.loads, path.open())} if path.exists() else set()

    def save(name, seed, **rec):
        rec = dict(model=name, seed=seed, manifest=manifest, source=source(name, seed), **rec)
        valid(rec)
        tmp = path.with_suffix(".tmp")  # the file is replaced whole, so an interruption leaves no partial line
        tmp.write_text((path.read_text() if path.exists() else "") + json.dumps(rec) + "\n", newline="\n")
        os.replace(tmp, path)
        print("scored", name, seed, flush=True)

    def scorer(model):
        model.eval().to(base19.DEV)
        return lambda triples: base19.score(model, tok, [(query(q, given), p) for q, given, p in triples])

    def full(name, seed, model):
        f = scorer(model)
        orders = base19.iterative(model, tok, recall_rows)
        save(name, seed, margins=margins(f, items), natural=top1(f, rows, steps), natural_empty=top1(f, rows, steps, True),
             recall_worst=[max(o.index(i) for i in r["chain"]) + 1 for o, r in zip(orders, recall_rows)])

    config = AutoConfig.from_pretrained(os.environ["A1_DIR"])
    base = AutoModelForSequenceClassification.from_config(config) if SMOKE else AutoModelForSequenceClassification.from_pretrained(os.environ["A1_DIR"])

    def load(sd):
        missing, unexpected = base.load_state_dict(sd, strict=False)
        assert not unexpected and all("position_ids" in k for k in missing)
        return base

    if ("hotpot_start", 0) not in done:
        full("hotpot_start", 0, base)
    for s in () if stage else SEEDS[: 1 if SMOKE else None]:
        if SMOKE:
            sd = {a: {k: v + 0.01 * torch.randn_like(v) if v.is_floating_point() else v for k, v in base.state_dict().items()}
                  for a in ARMS}
        else:
            sd = {a: tagged(f"{a}_s{s}") for a in ARMS}
        for a in sd:
            if (a, s) not in done:
                full(a, s, load(sd[a]))
        ns, d = sd["name_sufficient"], {n: sd["role_contrast"][n] - sd["name_sufficient"][n] for n in sd["name_sufficient"]}
        for r in RANKS:
            for kind in ("graft", "random"):
                if (f"{kind}_r{r}", s) not in done:
                    f = scorer(load(lowrank(ns, d, r, rand=kind == "random", seed=s)))
                    save(f"{kind}_r{r}", s, hard_margins=margins(f, hard), natural=top1(f, rows, steps) if kind == "graft" else None)
    if not SMOKE and ("public_568M", 0) not in done:
        name, rev = PUBLIC
        big_tok = AutoTokenizer.from_pretrained(name, revision=rev)
        big = AutoModelForSequenceClassification.from_pretrained(name, revision=rev, torch_dtype=torch.float16).eval().to(base19.DEV)

        @torch.inference_mode()
        def f(triples):
            pairs = [("\n".join([q, *reversed(g)]), p) for q, g, p in triples]
            order = sorted(range(len(pairs)), key=lambda i: sum(map(len, pairs[i])))
            z = np.empty(len(pairs))
            for k in range(0, len(order), 16):
                idx = order[::-1][k : k + 16]  # longest first, so a memory failure would show at once
                enc = big_tok([pairs[i][0] for i in idx], [pairs[i][1] for i in idx], truncation="longest_first", max_length=1024,
                              padding=True, return_tensors="pt").to(base19.DEV)
                z[idx] = big(**enc).logits.float().view(-1).cpu().numpy()
            return z

        save("public_568M", 0, margins=margins(f, items), natural=top1(f, rows, steps), natural_empty=top1(f, rows, steps, True))


if __name__ == "__main__":
    main()
