"""Score the grafts of the exp19 models. Raw outcomes only, no analysis. Needs MODELS_DIR (exp19), A1_DIR, TRAIN, OUT."""
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path[:0] = [str(EXP / "exp19_evidence_controls"), str(EXP / "exp12_matched_control")]
spec = importlib.util.spec_from_file_location("exp19_score", EXP / "exp19_evidence_controls/score.py")
base19 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base19)
from data import chain, paragraphs_of  # noqa: E402
from evaluate import tagged  # noqa: E402
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

SEEDS, RANKS, N_RANDOM = (0, 1, 2), (1, 2, 4, 8, 16, 32, 64), 5
WITH_RECALL = ("question_only", "evidence", "rank1", "rank2", "rank4", "rank8", "rank16")
SMOKE = bool(os.environ.get("SMOKE"))
VARIANTS = ("question_only", "evidence", *(f"rank{r}" for r in RANKS), *(f"random{k}" for k in range(N_RANDOM)), "without_top2")


def variants(q, e, seed):
    """Weights of every variant. All grafts take the full change of biases and normalization, as in exp12 and exp19."""
    yield "question_only", q
    yield "evidence", e
    d = {n: e[n] - q[n] for n in q}
    # Matrices with a side of 1 or 2 (token types, output layer) keep the full change, as in the earlier rank-2 grafts
    svd = {n: torch.linalg.svd(d[n], full_matrices=False) for n in d if d[n].dim() == 2 and min(d[n].shape) > 2}
    assert all(min(d[n].shape) > max(RANKS) for n in svd)

    def part(n, a, b):
        U, S, V = svd[n]
        return (U[:, a:b] * S[a:b]) @ V[a:b]

    def build(f):
        return {n: q[n] + (f(n) if n in svd else d[n]) for n in q}

    for r in RANKS:
        yield f"rank{r}", build(lambda n: part(n, 0, r))
    def basis(shape, avoid, g):
        """Random orthonormal columns, orthogonal to `avoid`"""
        R = torch.randn(shape, generator=g)
        for _ in range(2):
            R = torch.linalg.qr(R - avoid @ (avoid.T @ R)).Q
        return R

    for k in range(N_RANDOM):
        g = torch.Generator().manual_seed(2100 + 10 * seed + k)

        def rand(n):
            """Components 1 and 2 plus random directions outside them, with the singular values of components 3 to 16"""
            U, S, V = svd[n]
            left, right = basis((U.shape[0], 14), U[:, :2], g), basis((V.shape[1], 14), V[:2].T, g)
            return part(n, 0, 2) + (left * S[2:16]) @ right.T

        yield f"random{k}", build(rand)
    yield "without_top2", build(lambda n: d[n] - part(n, 0, 2))


def main():
    out = Path(os.environ["OUT"])
    ids = [i for i, _ in json.loads((HERE / "allocation.json").read_bytes())["test"]]
    if SMOKE:
        ids = ids[:1] + ids[-1:]
    want, by = set(ids), {}
    for line in open(os.environ["TRAIN"], encoding="utf8"):
        r = json.loads(line)
        if r["id"] in want:
            by[r["id"]] = dict(q=r["question"], p=paragraphs_of(r)[1], chain=chain(r), names=[d["answer"] for d in r["question_decomposition"][:-1]])
    rows = [by[i] for i in ids]
    tok = AutoTokenizer.from_pretrained(os.environ["A1_DIR"])
    given = [r["chain"][:-1] for r in rows]
    pools = [[j for j in range(20) if j not in g] for g in given]
    hashes = json.loads((EXP / "exp19_evidence_controls/results/run.json").read_bytes())["hashes"]
    # A record is reused only if questions, texts, models and commit are the same
    manifest = hashlib.sha256(json.dumps([os.environ.get("PIN"), hashes, [[i, by[i]] for i in ids]]).encode()).hexdigest()
    path = out / "raw.jsonl"

    def read():
        done = [json.loads(x) for x in path.open()] if path.exists() else []
        assert all(z["manifest"] == manifest and all(len(z[k]) == len(ids) for k in ("correct", "empty", "names")) for z in done)
        keys = [(z["model"], z["seed"]) for z in done]
        assert len(keys) == len(set(keys))
        return set(keys)

    if SMOKE:
        config = AutoConfig.from_pretrained(os.environ["A1_DIR"])
        model = AutoModelForSequenceClassification.from_config(config)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(os.environ["A1_DIR"])
    model.eval().to(base19.DEV)

    def first(given_):
        return [int(o[0] == r["chain"][-1]) for o, r in zip(base19.ranked(model, tok, rows, given_, pools), rows)]

    def worst(orders):
        assert all(sorted(o) == list(range(20)) for o in orders)
        return [max(o.index(i) for i in r["chain"]) + 1 for o, r in zip(orders, rows)]

    for seed in SEEDS[: 1 if SMOKE else None]:
        done = read()
        if all((v, seed) in done for v in VARIANTS):
            continue
        if SMOKE:
            q = {k: v.float().cpu().clone() for k, v in model.state_dict().items() if v.is_floating_point()}
            e = {k: v + 0.01 * torch.randn_like(v) for k, v in q.items()}
        else:
            for k in ("question_only", "evidence"):  # exactly the models of exp19
                f = Path(os.environ["MODELS_DIR"]) / f"{k}_s{seed}/model/model.safetensors"
                assert hashlib.sha256(f.read_bytes()).hexdigest() == hashes[f"{k}_s{seed}"], f
            q, e = tagged(f"question_only_s{seed}"), tagged(f"evidence_s{seed}")
        for name, sd in variants(q, e, seed):
            if (name, seed) in done:
                continue
            missing, unexpected = model.load_state_dict(sd, strict=False)
            assert not unexpected and all("position_ids" in k for k in missing)
            rec = dict(model=name, seed=seed, manifest=manifest, correct=first(given), empty=first([[]] * len(rows)),
                       names=[int(j == r["chain"][-1]) for j, r in zip(base19.names_only(model, tok, rows, pools), rows)])
            if name in WITH_RECALL:
                rec["iterative"] = worst(base19.iterative(model, tok, rows))
            if name == "question_only":
                rec["oneshot"] = worst(base19.ranked(model, tok, rows, [[]] * len(rows), [list(range(20))] * len(rows)))
            tmp = path.with_suffix(".tmp")  # the file is replaced whole, so an interruption leaves no partial line
            tmp.write_text((path.read_text() if path.exists() else "") + json.dumps(rec) + "\n", newline="\n")
            os.replace(tmp, path)
            print("scored", name, seed, flush=True)


if __name__ == "__main__":
    main()
