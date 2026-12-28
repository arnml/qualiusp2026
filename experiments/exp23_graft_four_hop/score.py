"""Score the models on the exp13 four-hop questions. Raw ranks only, no analysis. Needs MODELS_DIR (exp19), A1_DIR, DEV_FILE, TRAIN, OUT.

Grafts are built by exp21 `variants` and questions are ranked by exp19 `iterative` and `ranked`, unchanged.
"""
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
spec = importlib.util.spec_from_file_location("exp21_score", EXP / "exp21_benefit_by_rank/score.py")
exp21 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp21)  # also puts exp19 and exp12 on the path
base19 = exp21.base19
from data import chain, paragraphs_of  # noqa: E402  (exp12)
from evaluate import tagged  # noqa: E402  (exp12)
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

SEEDS = (0, 1, 2)
MODELS = ("question_only", "evidence", "rank2", "rank16")
SMOKE = bool(os.environ.get("SMOKE"))  # random weights and two questions, checks the code path only


def main():
    out = Path(os.environ["OUT"])
    ids = [r[0] for r in json.loads((HERE / "allocation.json").read_bytes())["test"]]
    if SMOKE:
        ids = ids[:1] + ids[-1:]
    want, by = set(ids), {}
    for path in (os.environ["DEV_FILE"], os.environ["TRAIN"]):
        for line in open(path, encoding="utf8"):
            r = json.loads(line)
            if r["id"] in want:
                by[r["id"]] = dict(q=r["question"], p=paragraphs_of(r)[1], chain=chain(r))
    rows = [by[i] for i in ids]
    assert all(len(r["p"]) == 20 and len(set(r["chain"])) == 4 for r in rows)
    tok = AutoTokenizer.from_pretrained(os.environ["A1_DIR"])
    hashes = json.loads((EXP / "exp19_evidence_controls/results/run.json").read_bytes())["hashes"]
    allocation = hashlib.sha256((HERE / "allocation.json").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    pin = "smoke" if SMOKE else os.environ["PIN"]
    assert SMOKE or base19.DEV == "cuda"
    manifest = hashlib.sha256(json.dumps([pin, hashes, [[i, by[i]] for i in ids]]).encode()).hexdigest()
    path = out / "raw.jsonl"

    def read():
        done = [json.loads(x) for x in path.open()] if path.exists() else []
        assert all(z["manifest"] == manifest and len(z["iterative"]) == len(z["oneshot"]) == len(ids) for z in done)
        keys = [(z["model"], z["seed"]) for z in done]
        assert len(keys) == len(set(keys))
        return set(keys)

    if SMOKE:
        model = AutoModelForSequenceClassification.from_config(AutoConfig.from_pretrained(os.environ["A1_DIR"]))
    else:
        model = AutoModelForSequenceClassification.from_pretrained(os.environ["A1_DIR"])
    model.eval().to(base19.DEV)

    def worst(orders):
        """Rank (from 1) of the worst-placed support: full-support recall@k is worst <= k"""
        assert all(sorted(o) == list(range(20)) for o in orders)
        return [max(o.index(i) for i in r["chain"]) + 1 for o, r in zip(orders, rows)]

    for seed in SEEDS[: 1 if SMOKE else None]:
        done = read()
        if all((m, seed) in done for m in MODELS):
            continue
        if SMOKE:
            import torch

            q = {k: v.float().cpu().clone() for k, v in model.state_dict().items() if v.is_floating_point()}
            e = {k: v + 0.01 * torch.randn_like(v) for k, v in q.items()}
        else:
            for k in ("question_only", "evidence"):  # exactly the models of exp19
                f = Path(os.environ["MODELS_DIR"]) / f"{k}_s{seed}/model/model.safetensors"
                assert hashlib.sha256(f.read_bytes()).hexdigest() == hashes[f"{k}_s{seed}"], f
            q, e = tagged(f"question_only_s{seed}"), tagged(f"evidence_s{seed}")
        for name, sd in exp21.variants(q, e, seed):
            if name not in MODELS or (name, seed) in done:
                continue
            missing, unexpected = model.load_state_dict(sd, strict=False)
            assert not unexpected and all("position_ids" in k for k in missing)
            start = time.time()
            rec = dict(model=name, seed=seed, manifest=manifest, allocation=allocation, iterative=worst(base19.iterative(model, tok, rows)),
                       oneshot=worst(base19.ranked(model, tok, rows, [[]] * len(rows), [list(range(20))] * len(rows))))
            # 20+19+18+17 passes per question iteratively, 20 in one shot
            rec.update(start=start, end=time.time(), passes=94 * len(rows))
            tmp = path.with_suffix(".tmp")  # the file is replaced whole, so an interruption leaves no partial line
            tmp.write_text((path.read_text() if path.exists() else "") + json.dumps(rec) + "\n", newline="\n")
            os.replace(tmp, path)
            print("scored", name, seed, round(rec["end"] - start), "s", flush=True)


if __name__ == "__main__":
    main()
