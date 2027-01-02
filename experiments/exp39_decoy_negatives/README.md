# Experiment 39: does training on the decoys as negatives help on decoy questions?

[Protocol](PROTOCOL.md) registered before any fit, with two amendments made before any score. One Kaggle T4,
2027-01-01/02, 9.8 h, no failure. 30 fits of the three marked arms and 10 of the unmarked fourth arm. A **decoy** is a
passage that is no evidence and already contains the bridge name.

## Result: rejected

744 decoy questions, 247 linked groups (171 over the whole file), 1,318 guard questions, mean of five seeds.

| Sel-Evidence iterative, points of exact set | linked groups | whole-file groups |
|---|---|---|
| decoy minus hard-no-bridge (primary, needed at least +3) | **−1.4 [−3.1, +0.2]** | −1.4 [−2.9, +0.3] |
| decoy minus random | −0.7 [−2.4, +0.9] | −0.7 [−2.3, +1.0] |
| guard: decoy minus random | −1.3 [−2.8, +0.0] | −1.3 [−2.9, −0.0] |

In the protocol's words: at this dose (3.5% of the pairs, 1,000 questions, one epoch) it does not gain 3 points over the
shared-word control. This says nothing about its gain over random negatives, nor that training cannot remove the effect.

The guard interval also reaches below −2 points, so "the others are not harmed" was not shown either.

## Exact set (%), text as written

| Arm | decoy, iterative | decoy, one shot | guard, iterative | decoy among the k picks | 2x2 name contrast |
|---|---|---|---|---|---|
| random | 38.9 | 36.6 | 76.7 | 37.3 | 7.9 |
| decoy | 38.2 | 36.9 | 75.3 | 35.7 | 6.9 |
| hard-no-bridge | 39.6 | 36.9 | 77.1 | 37.2 | 7.8 |
| all (no mark) | 44.3 | 38.6 | 81.4 | 34.2 | 7.9 |

## Secondary, Holm over four

| | Estimate (points) | Holm p |
|---|---|---|
| [rename_decoys minus original], decoy minus random arm | −0.6 [−1.7, +0.5] | 0.25 |
| decoy among the k picks, decoy minus hard-no-bridge | −1.5 [−2.9, −0.1] | 0.040 |
| one shot: decoy minus hard-no-bridge | +0.1 [−1.1, +1.1] | 0.94 |
| iterative minus first step, decoy minus random | −1.2 [−3.4, +0.9] | 0.25 |

The decoy arm picks a decoy in slightly fewer questions, and that does not turn into more exact sets.

## Fourth arm, all negatives (no mark)

Iterative, all minus random: +5.4 [3.1, 7.9] on the 744 and +4.7 [3.1, 6.5] on the guard. It has about 2.5 times as many
pairs and steps and a lower share of positives, so the gain cannot be put down to the decoys.

## Exploratory, planned before the results ([plan](../../research/exp39_reading/READING_PLAN.md))

- Decoy minus hard-no-bridge without a usable decoy −1.6 [−3.8, +0.4], with one −1.1 [−3.7, +1.4], with a lenient exact
  set −1.1 [−2.8, +0.5]. The result is not explained by decoys that could serve as evidence. The labels are a model's.
- The decision is "rejected" with each of the five seeds left out.
- The refitted random arm, seeds 0 to 2, gives exp38's picks' scores in every cell.
- On questions whose supports are in no training pair of any marked arm (599): −1.4 [−3.4, +0.5].
- [Training passages](../../research/train_negatives/RESULTS.md): 8.1% of the passages the decoy arm put into negative
  places could serve as evidence, against 0.8% in the hard arm (51 of 626 against 5, about 0.4% of that arm's negatives).
  This may have cost the decoy arm; the run does not say how much.

## Limits

The questions were all scored before: a screen, not a confirmation. One dose, one control, one epoch, 1,000 training
questions, one backbone.

## Files

`results/`: the run's `design.json`, `manifest.json`, `raw.jsonl`, `results.json`, `run.json`, `replay.json`, and the two
readings made by [the scripts written before the results](../../research/exp39_reading/). An independent script gives the
same numbers and decision as the run. Model weights stay on Kaggle.
