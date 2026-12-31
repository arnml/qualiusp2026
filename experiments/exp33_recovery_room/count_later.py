"""Second look of PROTOCOL.md: wrong later picks. python count_later.py"""
import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
SPLITS = ("b_eval", "b_tune", "b_train", "dev_fresh")


def main():
    by = {}
    for name in ("train", "dev"):
        with open(EXP / f"exp08_musique/data/musique_ans_v1.0_{name}.jsonl", encoding="utf8") as fh:
            by.update({r["id"]: r for r in map(json.loads, fh)})

    def supports(r):
        pos = {p["idx"]: i for i, p in enumerate(sorted(r["paragraphs"], key=lambda p: p["idx"]))}
        return {pos[d["paragraph_support_idx"]] for d in r["question_decomposition"]}

    out = {}
    for split in SPLITS:
        with gzip.open(EXP / f"exp14_benefit_router/results/rank_{split}.jsonl.gz", "rt") as fh:
            run = next(d for d in map(json.loads, fh) if d["config"] == "iter_iter")
        rows = [(order, supports(by[i])) for i, order in zip(run["ids"], run["orders"])]
        out[split] = {}
        for label, hops in (("all", (2, 3)), ("2hop", (2,)), ("3hop", (3,))):
            kept = [(o, g) for o, g in rows if len(g) in hops]
            later = [(o, g) for o, g in kept if o[0] in g and not g <= set(o[: len(g)])]
            rescued = sum(g <= set(o[: len(g) + 1]) for o, g in later)
            n = len(kept)
            out[split][label] = dict(n=n, wrong_later=len(later) / n, already_rescued_later=rescued / n,
                                     room_later=(len(later) - rescued) / n)
    (HERE / "results_later.json").write_text(json.dumps(out, indent=1) + "\n", newline="\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
