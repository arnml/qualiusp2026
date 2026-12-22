"""Fit one arm with the exp12 recipe: the 18,101 evidence pairs plus 5,120 extra pairs. python fit.py <arm> <seed>

ordinary         extra pairs from the same MuSiQue questions, one right and one other wrong passage per draw
name_sufficient  constructed passages; the wrong candidate is a person the passage does not name
role_contrast    the same constructed queries and right candidates; the wrong candidate is the other person named
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp12_matched_control"))
import train as exp12  # noqa: E402
from data import chain, paragraphs_of, query  # noqa: E402
from items import check, training_pairs  # noqa: E402

DRAWS = 16
N_EXTRA = 2560
ARMS = ("ordinary", "name_sufficient", "role_contrast")
original = exp12.examples


def extra(arm, rows):
    if arm != "ordinary":
        return [(query(q, [p]), b, y) for p, q, right, wrong in training_pairs(arm, DRAWS) for b, y in ((right, 1.0), (wrong, 0.0))]
    rng, out = np.random.default_rng(20), []
    steps = [(r, t) for r in rows for t in range(len(chain(r)))]
    for k in rng.choice(len(steps), N_EXTRA, replace=len(steps) < N_EXTRA):
        r, t = steps[k]
        ch, paras = chain(r), paragraphs_of(r)[1]
        q = query(r["question"], [paras[i] for i in ch[:t]])
        out += [(q, paras[rng.choice(ch[t:])], 1.0), (q, paras[rng.choice([i for i in range(len(paras)) if i not in ch])], 0.0)]
    return out


def main():
    arm, seed = sys.argv[1], sys.argv[2]
    assert arm in ARMS
    check()

    def examples(rows, mode, n_neg=6):
        more = extra(arm, rows)
        assert len(more) == 2 * N_EXTRA and sum(y for *_, y in more) == N_EXTRA
        return original(rows, mode, n_neg) + more

    exp12.examples = examples
    sys.argv = ["train.py", "--mode", "iter", "--tag", f"{arm}_s{seed}", "--seed", seed, "--n-questions", "1000", "--save-every", "1000000", *sys.argv[3:]]  # no partial checkpoints
    exp12.main()


if __name__ == "__main__":
    main()
