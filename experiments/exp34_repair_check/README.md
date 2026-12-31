# Experiment 34: repairing a wrong later pick without training (negative)

**Both pass marks fail, so the fix is dropped for this selector.** Dropping the wrong pick and picking again recovers
less than the 5 points needed, and the leave-one-out score is a poor detector of the wrong pick. Rules in
[PROTOCOL.md](PROTOCOL.md), registered at fde32f2 after a [pre-run review](../reviews/exp34_prerun_codex.md).

Selector: Sel-Evidence of exp09. Saved rankings of exp10, `holdout` and `test`, 1,273 questions with 2 or 3 supports.
The replay check chose the saved pick in 100% of the 215 cases.

| | Pooled | `test` only | Mark |
|---|---|---|---|
| Recovered, wrong pick named by labels (points of all questions) | **4.2** (95% 3.1 to 5.3) | 6.3 | at least 5.0, both |
| AUC of the leave-one-out score | **0.62** (95% 0.57 to 0.66) | 0.63 | at least 0.75, both |
| AUC of "a later pick is worse", reading nothing | 0.83 | 0.89 | score must beat it |
| Recovered when the score names the pick to drop | 2.6 | 4.2 | descriptive |

- 16.9% of questions are cases (first pick right, a later one wrong, not completed by one more pick). The repair
  completes a quarter of them with the labels naming the wrong pick. The first new pick is a support in 34%.
- By size: 2 supports recover 3.3 points, 3 supports 6.5 points.
- The repair mark fails narrowly: its interval includes 5, and `test` alone is above it. The spotting mark fails clearly.

**Limits.** One small selector, 20 candidates, one repair per question, and only one way to spot the wrong pick (score
each pick given the others). It does not test training a model to go back, or other detectors.

Run: `uv run python test_code.py`, then `uv run python check.py` (about 20 minutes on a CPU). Output in
[results/](results/).
