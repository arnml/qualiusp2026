"""Fit one arm with the recipe of experiment 20: 18,101 evidence pairs plus 5,120 constructed ones. python train_arm.py <arm> <seed>"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp12_matched_control"))
import train as exp12  # noqa: E402
from cases import ARMS, check, training_pairs  # noqa: E402
from data import query  # noqa: E402

original = exp12.examples


def main():
    arm, seed = sys.argv[1], sys.argv[2]
    assert arm in ARMS
    check()

    def examples(rows, mode, n_neg=6):
        more = [(query(q, [p]), b, y) for p, q, right, wrong in training_pairs(arm) for b, y in ((right, 1.0), (wrong, 0.0))]
        assert len(more) == 5120
        return original(rows, mode, n_neg) + more

    exp12.examples = examples
    sys.argv = ["train.py", "--mode", "iter", "--tag", f"{arm}_s{seed}", "--seed", seed, "--n-questions", "1000", "--save-every", "1000000", *sys.argv[3:]]
    exp12.main()


if __name__ == "__main__":
    main()
