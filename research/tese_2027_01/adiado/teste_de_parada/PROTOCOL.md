# Experiment 32: a kill test for stopping without the number of hops (draft, not registered until committed)

No selector is trained. This decides whether "a selector that knows when its evidence chain is complete" is worth
building.

## Questions

MuSiQue training file (pinned), 20 candidates, no subquestion shared with the 1,000 fitted questions, not in any
exp13 set nor in the exp19 test set: the 1,156 questions of exp25 (3 and 4 hops) and about 1,156 two-hop questions
added by whole linked groups. The official dev file stays unused. Many of these questions were scored before, so
this is a screen, not a confirmation. The mix of hops is not MuSiQue's natural one.

## Scores

Sel-Evidence of exp19, seeds 0 to 2, checked by hash. Six greedy steps that ignore the true number of hops, all
candidate scores saved. Positions after the sixth are ordered by the sixth step's scores.

## Rules compared

| Rule | Size of the set |
|---|---|
| gold k | the true number of hops (upper reference, not usable in practice) |
| fixed | one K for every question (for coverage, a mix of K and K+1 so the target is met as tightly as by the others) |
| threshold | leading picks whose score reaches one threshold |
| logistic | first prefix that a logistic regression (last score, next score, gap, size) calls complete |

Two folds of whole linked groups: each parameter and regression is fitted on one fold and evaluated on the other.
Two ways to set the parameter: best exact set, and smallest set that reaches 80% or 90% whole-chain coverage
(finite-sample conformal target on questions). Outcomes are averaged over the three seeds; intervals are from
10,000 bootstrap draws over linked groups (seed 32).

## Kill rules, fixed before running

| Test | Keep the claim only if |
|---|---|
| K1, guarantee | at 90% coverage, the best adaptive rule's mean set is at least 15% smaller than the calibrated fixed K |
| K2, audit | the best rule without k loses at least 3 points of exact set against gold k, interval above 0 |

Fail both: drop the direction. The thresholds are proposals; change them before running, not after.

## Limits

- The conformal target is per question; questions inside a group are not exchangeable, so the achieved coverage on
  the held-out fold is what counts and is reported.
- The logistic rule is a simple stand-in for the learned stop of S²LMR (arXiv 2611.28995), not a copy of it.
- A pass shows room for a method. It is not the method: a completeness-trained stop would come after.

## Still to do before running

- Adversarial review, as AGENTS.md asks.
- Commit this folder.

## Budget

One Kaggle T4, about 1 hour (estimate, not measured). Run with `kaggle kernels push -p .` from this folder.
The analysis can be repeated without a GPU: `python exp32_kaggle.py analyze <folder with scores.npz>`.
