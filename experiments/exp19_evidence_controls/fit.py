"""Fit one selector with the exp12 recipe. Only the text placed in the query differs between the three kinds.

evidence       question + the annotated passages of the earlier steps (exp12 'iter')
question_only  question alone (exp12 'ctrl')
mismatched     question + the earlier-step passages of ANOTHER training question at the same step (donors.json)
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp12_matched_control"))
import train as exp12  # noqa: E402
from data import chain, paragraphs_of, query  # noqa: E402

KINDS = {"question_only": "ctrl", "evidence": "iter", "mismatched": "iter"}
original = exp12.examples


def mismatched(rows, mode, n_neg=6):
    give = json.loads((HERE / "donors.json").read_bytes())["steps"]
    ref, out = iter(original(rows, "iter", n_neg)), []
    for qi, r in enumerate(rows):
        ch = chain(r)
        for t in range(len(ch)):
            if t:
                other = rows[give[str(t)][str(qi)]]
                q = query(r["question"], [paragraphs_of(other)[1][i] for i in chain(other)[:t]])
            else:
                q = r["question"]
            for _ in range(len(ch) - t + n_neg):
                _, p, y = next(ref)
                out.append((q, p, y))
    assert next(ref, None) is None
    return out


def main():
    kind, seed = sys.argv[1], sys.argv[2]
    if kind == "mismatched":
        exp12.examples = mismatched
    sys.argv = ["train.py", "--mode", KINDS[kind], "--tag", f"{kind}_s{seed}", "--seed", seed, "--n-questions", "1000", *sys.argv[3:]]
    exp12.main()


if __name__ == "__main__":
    main()
