"""Score every model once. Saves raw rankings and margins, no analysis here. Needs MODELS_DIR, A1_DIR, TRAIN, OUT."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp12_matched_control"))
from data import chain, encode, paragraphs_of, query  # noqa: E402
from evaluate import lowrank, tagged  # noqa: E402
from roles import build, check  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = (0, 1, 2)
STEPS = 4
SMOKE = bool(os.environ.get("SMOKE"))  # random weights and training questions, checks the code path only


@torch.inference_mode()
def score(model, tok, pairs, batch=128):
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
    out = np.empty(len(pairs), dtype=np.float64)
    for s in range(0, len(order), batch):
        idx = order[s : s + batch]
        enc = encode(tok, [pairs[i][0] for i in idx], [pairs[i][1] for i in idx]).to(DEV)
        out[idx] = model(**enc).logits.float().view(-1).cpu().numpy()
    assert np.isfinite(out).all()
    return out


def ranked(model, tok, rows, given, pools):
    pairs = [(query(r["q"], [r["p"][i] for i in g]), r["p"][j]) for r, g, pool in zip(rows, given, pools) for j in pool]
    s, out, k = score(model, tok, pairs), [], 0
    for pool in pools:
        z = s[k : k + len(pool)]
        k += len(pool)
        out.append([pool[i] for i in sorted(range(len(pool)), key=lambda i: (-z[i], pool[i]))])
    return out


def names_only(model, tok, rows, pools):
    """Replace the earlier passages by their answers alone, the names that link one step to the next."""
    pairs = [(query(r["q"], r["names"]), r["p"][j]) for r, pool in zip(rows, pools) for j in pool]
    z, k, best = score(model, tok, pairs), 0, []
    for pool in pools:
        best.append(pool[int(np.argmax(z[k : k + len(pool)]))])
        k += len(pool)
    return best


def iterative(model, tok, rows):
    picked, rest = [[] for _ in rows], [list(range(20)) for _ in rows]
    for _ in range(STEPS):
        for i, o in enumerate(ranked(model, tok, rows, picked, rest)):
            picked[i], rest[i] = picked[i] + [o[0]], o[1:]
        rest_sorted = rest
        rest = [sorted(x) for x in rest]
    return [p + r for p, r in zip(picked, rest_sorted)]


def role_margins(model, tok, items):
    """score(biography of person 0) - score(biography of person 1), for 4 versions, 2 single-name prefixes, no prefix."""
    pairs = []
    for it in items:
        for p in [v[2] for v in it["versions"] + it["single"]] + [None]:
            q = query(it["question"], [p] if p else [])
            pairs += [(q, b) for b in it["bios"]]
    s = score(model, tok, pairs).reshape(len(items), 7, 2)
    return np.round(s[:, :, 0] - s[:, :, 1], 5).tolist()


def models():
    if SMOKE:
        from transformers import AutoConfig

        for name in ("question_only", "evidence"):
            torch.manual_seed(len(name))
            yield name, 0, AutoModelForSequenceClassification.from_config(AutoConfig.from_pretrained(os.environ["A1_DIR"]))
        return
    base = AutoModelForSequenceClassification.from_pretrained(os.environ["A1_DIR"])

    def load(sd):
        missing, unexpected = base.load_state_dict(sd, strict=False)
        assert not unexpected and all("position_ids" in k for k in missing)
        return base

    yield "hotpot_start", 0, base
    for s in SEEDS:
        q, e, m = (tagged(f"{k}_s{s}") for k in ("question_only", "evidence", "mismatched"))
        d = {n: e[n] - q[n] for n in q}
        yield "question_only", s, load(q)
        yield "evidence", s, load(e)
        yield "mismatched", s, load(m)
        yield "rank2", s, load(lowrank(q, d, 2))
        yield "vectors_only", s, load({n: q[n] + d[n] if d[n].dim() == 1 else q[n] for n in q})


def main():
    out = Path(os.environ["OUT"])
    alloc = json.loads((HERE / "allocation.json").read_bytes())
    ids = [i for i, _ in alloc["test"]]
    if SMOKE:
        ids = json.loads((HERE.parent / "exp12_matched_control/split_ids.json").read_bytes())["train"][-2:]
    want, by = set(ids), {}
    for line in open(os.environ["TRAIN"], encoding="utf8"):
        r = json.loads(line)
        if r["id"] in want:
            by[r["id"]] = dict(q=r["question"], p=paragraphs_of(r)[1], chain=chain(r), names=[d["answer"] for d in r["question_decomposition"][:-1]])
    rows = [by[i] for i in ids]
    items = build()
    digest = check(items)
    if SMOKE:
        items = items[:4]
    tok = AutoTokenizer.from_pretrained(os.environ["A1_DIR"])
    given = [r["chain"][:-1] for r in rows]
    pools = [[j for j in range(20) if j not in g] for g in given]
    path = out / "raw.jsonl"
    done = {(z["model"], z["seed"]) for z in map(json.loads, path.open())} if path.exists() else set()
    for name, seed, model in models():
        if (name, seed) in done:
            continue
        model.eval().to(DEV)
        rec = dict(model=name, seed=seed, roles_sha=digest)
        rec["final_correct"] = [int(o[0] == r["chain"][-1]) for o, r in zip(ranked(model, tok, rows, given, pools), rows)]
        rec["final_empty"] = [int(o[0] == r["chain"][-1]) for o, r in zip(ranked(model, tok, rows, [[]] * len(rows), pools), rows)]
        rec["final_names"] = [int(j == r["chain"][-1]) for j, r in zip(names_only(model, tok, rows, pools), rows)]
        for key, orders in (("iterative", iterative(model, tok, rows)),
                            ("oneshot", ranked(model, tok, rows, [[]] * len(rows), [list(range(20))] * len(rows)))):
            assert all(sorted(o) == list(range(20)) for o in orders)
            # rank (from 1) of the worst-placed support: full-support recall@k is worst <= k
            rec[key] = [max(o.index(i) for i in r["chain"]) + 1 for o, r in zip(orders, rows)]
        rec["roles"] = role_margins(model, tok, items)
        with path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print("scored", name, seed, flush=True)


if __name__ == "__main__":
    main()
