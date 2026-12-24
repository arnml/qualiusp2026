"""Score the models of one seed and save raw outcomes. No analysis. python score_arms.py <seed>. Needs MODELS_DIR, A1_DIR, TRAIN, OUT."""
import hashlib
import json
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp20_role_contrast"))
import score as exp20  # noqa: E402  (margins, natural top-1 and the exp19 scorer)
from cases import ARMS, HELD_OUT, check, test_items  # noqa: E402

RANKS = (1, 2, 4, 8, 16, 32)
SMOKE = bool(os.environ.get("SMOKE"))


def main():
    seed, out = int(sys.argv[1]), Path(os.environ["OUT"])
    digest, items = check(), test_items()
    steps = json.loads((HERE.parent / "exp20_role_contrast/natural.json").read_bytes())
    recall_ids = [i for i, _ in json.loads((HERE.parent / "exp19_evidence_controls/allocation.json").read_bytes())["test"]]
    if SMOKE:
        items, steps, recall_ids = [z for z in items if z["draw"] < 2 and z["rel"] < 1], steps[:2], recall_ids[:2]
    held = [z for z in items if z["pattern"] in HELD_OUT]
    want, rows = {s[0] for s in steps} | set(recall_ids), {}
    for line in open(os.environ["TRAIN"], encoding="utf8"):
        r = json.loads(line)
        if r["id"] in want:
            rows[r["id"]] = dict(q=r["question"], p=exp20.paragraphs_of(r)[1], chain=exp20.chain(r))
    assert set(rows) == want
    recall_rows = [rows[i] for i in recall_ids]
    tok = exp20.AutoTokenizer.from_pretrained(os.environ["A1_DIR"])
    base = exp20.AutoModelForSequenceClassification.from_pretrained(os.environ["A1_DIR"])
    start = {k: v.float().clone() for k, v in base.state_dict().items()}

    def load(sd):
        missing, unexpected = base.load_state_dict(sd, strict=False)
        assert not unexpected and all("position_ids" in k for k in missing)
        return base.eval().to(exp20.base19.DEV)

    def scorer(model):
        return lambda triples: exp20.base19.score(model, tok, [(exp20.query(q, given), p) for q, given, p in triples])

    sha = {a: hashlib.sha256((Path(os.environ["MODELS_DIR"]) / f"{a}_s{seed}/model/model.safetensors").read_bytes()).hexdigest() for a in ARMS} if not SMOKE else {}
    sd = {a: exp20.tagged(f"{a}_s{seed}") if not SMOKE else {k: v + 0.01 * torch.randn_like(v) for k, v in start.items()} for a in ARMS}
    records = []

    def save(name, **rec):
        records.append(dict(model=name, seed=seed, digest=digest, source=sha, **rec))
        print("scored", name, seed, flush=True)

    for a in ARMS:
        model = load(sd[a])
        orders = exp20.base19.iterative(model, tok, recall_rows)
        save(a, margins=exp20.margins(scorer(model), items), natural=exp20.top1(scorer(model), rows, steps),
             recall_worst=[max(o.index(i) for i in r["chain"]) + 1 for o, r in zip(orders, recall_rows)])
    d = {n: sd["intervening"][n] - start[n] for n in start}
    for r in RANKS:
        for kind in ("graft", "random"):
            f = scorer(load(exp20.lowrank(start, d, r, rand=kind == "random", seed=seed)))
            save(f"{kind}_r{r}", held_margins=exp20.margins(f, held))
    path = out / f"raw_s{seed}.jsonl"  # written once, when the seed is complete
    path.with_suffix(".tmp").write_text("".join(json.dumps(z) + "\n" for z in records), newline="\n")
    os.replace(path.with_suffix(".tmp"), path)


if __name__ == "__main__":
    main()
