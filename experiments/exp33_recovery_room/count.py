"""Counts of PROTOCOL.md on the saved rankings of exp14. python count.py"""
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
        recall5 = sum(g <= set(o[:5]) for o, g in rows) / len(rows)  # to check against exp14
        kept = [(o, g) for o, g in rows if len(g) in (2, 3)]
        n = len(kept)
        wrong = [(o, g) for o, g in kept if o[0] not in g]
        rescued = sum(g <= set(o[: len(g) + 1]) for o, g in wrong)
        out[split] = dict(
            n=n, all_questions=len(rows), recall5_all=round(recall5, 4),
            exact_k=sum(g <= set(o[: len(g)]) for o, g in kept) / n,
            found_k_plus_1=sum(g <= set(o[: len(g) + 1]) for o, g in kept) / n,
            wrong_first=len(wrong) / n, already_rescued=rescued / n, room=(len(wrong) - rescued) / n,
        )
    (HERE / "results.json").write_text(json.dumps(out, indent=1) + "\n", newline="\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
