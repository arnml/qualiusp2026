# The passages exp39 puts into negative places: labels (exploratory)

Plan: PLAN.md, committed before the export and the labels. Labels are by a language model, not by people. The rater saw no arm; the key was opened after all labels were merged. No exp39 score had been seen.

| Of the 626 passages in each arm | decoy arm | hard arm | difference, points |
|---|---|---|---|
| States a needed fact (S) | 22.2% [18.3, 26.3] (139) | 2.2% [1.2, 3.4] (14) | +20.0 [+16.3, +23.8] |
| Uncertain (U) | 14.9% [11.7, 18.1] (93) | 2.7% [1.4, 4.3] (17) | +12.1 [+9.0, +15.4] |
| Wrong negative: S for the step trained or a later one | 8.1% [5.9, 10.6] (51) | 0.8% [0.2, 1.5] (5) | +7.3 [+5.0, +9.8] |
| S for an earlier step only | 14.1% [10.8, 17.6] (88) | 1.4% [0.6, 2.4] (9) | +12.6 [+9.5, +15.9] |

Intervals resample the 329 training questions (10,000 draws, seed 20270102); the plan asked only for shares.

Second rater, same model and instructions, 150 pairs: 146 equal, kappa 0.918; S against the rest 148 of 150. This shows consistency, not correctness.

## Reading
The decoy arm was taught to reject more usable evidence than the hard arm: 51 of its 626 inserted passages against 5. By the plan, that counts against its gain, or may explain its lack of one. The 51 are about 0.4% of all negatives of the arm (14,028), and they sit where the arm differs from the control.

Not covered: drawn decoys that were already negatives in every arm, and the other drawn negatives.
