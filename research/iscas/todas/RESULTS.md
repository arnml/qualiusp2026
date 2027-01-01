# Decoy labels and the recount of exp38 (exploratory)

Plan: PLAN.md, committed before the labels. No registered mark of exp38 or exp39 changes. Labels are by a language model, not by people.

Labels of the 2000 pairs: S 351, U 255, N 1394.
Second rater (same model, same instructions, 200 pairs, seed 20270101): 192 equal, kappa 0.92; S against the rest 200 of 200. This shows consistency, not correctness.
Against the first reading of the sample of 50: 42 equal, kappa 0.70; S against the rest 49 of 50.

Points of exact set, 95% interval over linked groups.

## Linked groups of exp37

| Questions | n | Name contrast, iterative | Renamed decoys minus original | Iterative minus first step | First step | One shot |
|---|---|---|---|---|---|---|
| All questions | 744 | 7.8 [5.8, 10.1] | 6.4 [4.1, 9.0] | 7.5 [5.4, 9.8] | 0.3 [-0.2, 0.9] | 0.4 [-0.2, 1.1] |
| No S decoy | 499 | 6.3 [4.1, 8.8] | 5.4 [3.1, 8.0] | 6.1 [4.0, 8.7] | 0.2 [-0.3, 0.6] | 0.2 [-0.5, 0.8] |
| No S and no U decoy | 388 | 6.6 [4.2, 9.1] | 5.3 [3.0, 7.9] | 6.3 [3.9, 8.8] | 0.3 [-0.2, 0.9] | 0.2 [-0.5, 1.1] |
| At least one S decoy | 245 | 11.0 [7.1, 15.2] | 8.4 [4.1, 13.6] | 10.3 [6.4, 14.6] | 0.7 [-0.5, 2.2] | 1.0 [-0.4, 2.6] |

## Groups over the whole file

| Questions | n | Name contrast, iterative | Renamed decoys minus original | Iterative minus first step | First step | One shot |
|---|---|---|---|---|---|---|
| All questions | 744 | 7.8 [5.9, 10.3] | 6.4 [4.3, 9.2] | 7.5 [5.6, 9.8] | 0.3 [-0.2, 1.1] | 0.4 [-0.2, 1.4] |
| No S decoy | 499 | 6.3 [4.3, 9.3] | 5.4 [3.3, 8.6] | 6.1 [4.1, 9.0] | 0.2 [-0.2, 0.8] | 0.2 [-0.4, 1.0] |
| No S and no U decoy | 388 | 6.6 [4.3, 9.8] | 5.3 [3.0, 8.8] | 6.3 [4.0, 9.5] | 0.3 [-0.2, 1.0] | 0.2 [-0.5, 1.3] |
| At least one S decoy | 245 | 11.0 [7.3, 14.3] | 8.4 [4.4, 12.5] | 10.3 [6.5, 13.7] | 0.7 [-0.5, 2.2] | 1.0 [-0.4, 2.8] |

## Decoy picked by the iterative selector, original names, and hops

| Questions | picked % | 2 / 3 / 4 hops |
|---|---|---|
| All questions | 37.4 | 367 / 341 / 36 |
| No S decoy | 28.5 | 210 / 268 / 21 |
| No S and no U decoy | 21.7 | 171 / 197 / 20 |
| At least one S decoy | 55.6 | 157 / 73 / 15 |

## Lenient exact set (an S decoy may stand in for the gold passage of a step it answers), original names

| Selector | strict | lenient | gain |
|---|---|---|---|
| iterative | 38.8 [33.4, 44.4] | 44.9 [39.2, 50.7] | 6.2 [3.6, 9.1] |
| first_step | 34.2 [28.9, 39.9] | 38.4 [33.1, 44.1] | 4.2 [2.2, 6.5] |
| oneshot | 36.7 [31.1, 42.5] | 41.5 [36.0, 47.3] | 4.8 [2.5, 7.6] |

Of the 351 S decoys, 164 answer the step that needs the bridge or a later one; 187 answer only an earlier step.

The subsets are chosen by what the decoys say, so they differ in hops and topics; comparing them is not causal.
