# Experiment 27: a residual trained to be zero under wrong evidence

**Result: negative.** The registered rule of [PROTOCOL.md](PROTOCOL.md) rejects the proposal as a method of our own.
The penalty that was supposed to make the correction harmless removes most of its gain.

This is a screening on questions that had been scored before. It confirms nothing.

## Run

Registered at e5cb225 after a [Codex pre-run review](../reviews/exp27_prerun_codex.md); the code was not reviewed again
after the changes. One Kaggle T4, 4.4 hours, 3 seeds, 1,156 questions in 186 linked groups. Raw outcomes, allocation
and log are in [results/](results/). The raw file hashes match `run.json`, and the analysis reproduces `results.json`.

## Accuracy (%, mean of 3 seeds)

| System | Exact set | Right prefix | Wrong prefix |
|---|---|---|---|
| q_only (frozen selector) | 38.6 | 73.5 | 73.5 |
| rule (title mentioned) | 40.0 | 74.6 | 72.6 |
| **residual** (proposal) | 42.1 | 76.5 | 73.5 |
| residual_nopenalty | 54.1 | 83.7 | 70.5 |
| concat | 58.1 | 82.9 | 46.5 |
| concat_wrong | 46.1 | 79.5 | 65.4 |
| e_iter | 50.5 | 77.0 | 41.6 |

"Right" and "wrong" are one-step accuracies at the later steps, with the gold earlier passages or with non-supporting
passages of the same question as prefix.

## Registered contrasts (points, 95% interval over linked groups)

| residual minus | Exact set | Wrong prefix |
|---|---|---|
| q_only | +3.5 [2.4, 4.7] | 0.0 [−0.3, 0.3] |
| rule | +2.1 [0.9, 3.3] | +0.9 [0.3, 1.4] |
| concat | −16.0 [−20.4, −11.6] | +27.0 [23.4, 30.5] |
| concat_wrong | −4.0 [−7.5, −0.8] | +8.1 [5.0, 10.9] |
| residual_nopenalty | −12.0 [−14.7, −9.4] | +2.9 [1.9, 4.0] |

The gain over the rule is under the 3-point margin, and the residual is more than 3 points short of concat on exact sets
(point estimate; its upper limit −11.6). Either is enough for "negative".

## Reading

- Under a wrong prefix the residual equals the frozen selector: the penalty taught it to add almost nothing there. It
  also added much less with a right prefix (76.5 against 83.7 without the penalty).
- **The design aimed at the wrong target.** Under greedy selection with k picks, a wrong earlier pick already loses the
  exact set, whatever the later step does. Robustness to a wrong prefix therefore cannot raise the exact-set score of
  this selection procedure. It could matter for a metric that gives partial credit, or for a search that keeps several
  chains; neither was tested.

## Seen after the fact (not registered; a lead, not a result)

The correction trained only on right prefixes and added to the frozen selector (residual_nopenalty) kept most of the
frozen selector's behaviour under a wrong prefix:

| residual_nopenalty minus | Exact set | Right prefix | Wrong prefix |
|---|---|---|---|
| concat | −4.1 [−7.5, −0.8] | +0.8 [−1.5, 3.1] | +24.0 [21.0, 27.1] |
| e_iter | +3.6 [0.0, 7.2] | +6.8 [4.4, 9.2] | +28.9 [25.5, 32.2] |

It trades 4 points of exact sets for 24 points under an artificial wrong prefix. Fitting a residual on a frozen model is
a known technique, so this is not by itself a new method.

concat, which starts from the question-only selector and trains on the later steps, also beats the earlier iteration
checkpoint (+7.6 [4.6, 10.8] on exact sets). The two differ in training data and schedule, so no cause is isolated.
