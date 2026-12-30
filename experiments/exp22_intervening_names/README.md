# Experiment 22: more examples with intervening names

[Protocol](PROTOCOL.md) registered at 51467b1, before training. Kaggle, two T4, 104 minutes, five seeds.

## Result: no useful gain

A case is solved only if both word orders of a held-out construction are right. Intervening arm minus adjacent arm,
99.17% intervals over 40 relations:

| Construction | Gain in cases solved (points) | Solved by the intervening arm | Decision |
|---|---|---|---|
| Report | −1.1 [−2.7, 0.5] | 0.0% | gain rejected |
| Relative | −0.1 [−0.3, 0.1] | 0.0% | gain rejected |
| Possessive | 0.0 [0.0, 0.0] | 0.0% | gain rejected |

As registered for this outcome: at this dose and with these sentences, such examples give no gain of 10 points on any
construction. This does not show that the model is unable to learn it.

## Descriptive (95% intervals)

- On patterns seen in exp20, the adjacent arm solves 79.0% of active and 73.9% of passive cases. The intervening arm
  solves 0.0% of both.
- Natural top-1 on the 301 exp20 steps: 49.7 against 50.4 (difference +0.7 [−1.6, 2.7]).
- Iterative recall@5 on the 526 exp19 questions: 84.0 against 83.0 (difference −1.0 [−2.3, 0.2]).

Both natural sets had been scored before, so they give no confirmatory evidence.

## Files

`results/` holds the raw rows of the five seeds, `results.json`, `run.json` and the Kaggle log. The hashes of the raw
files match `run.json`, and `decide.analyze` run again on them reproduces `results.json`.
