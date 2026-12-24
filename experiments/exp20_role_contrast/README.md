# Experiment 20: can role contrasts teach a small reranker the relation, and does it matter?

[Protocol](PROTOCOL.md) registered at 47a7ec0 before any fit or score, after an [adversarial review](../reviews/exp20_prerun_codex.md). Run on 2026-12-24 on two Kaggle T4s (2 h 30 min), script [exp20_kaggle.py](kaggle/exp20_kaggle.py). 15 fits: three arms, five seeds.

## Result

Differences in points, 95% intervals.

| Test | Difference | Seeds | Decision |
|---|---|---|---|
| 1. Solved cases, unseen relations and patterns, role-contrast − name-sufficient | **+72.1 [69.8, 74.3]** | 69.6 to 73.4 | supported |
| Both traps solved together | +2.6 [1.3, 3.9] | | above 0 |
| 2. Natural top-1, role-contrast − name-sufficient | **−3.0 [−5.6, −0.4]** | all five negative | rejected as useful |
| 3. Recall@5, role-contrast − ordinary | −2.0 [−3.9, −0.2] | one of five positive | inconclusive (limit: −3) |

**What we conclude.** Contrasting examples teach this small model to read who did what, for unseen verbs and in three of four unseen sentence patterns. They do **not** teach it in general: the fourth pattern fails. The training gives no benefit on natural steps, where accuracy falls slightly.

## The registered wording is too generous

The protocol allows the word *relation* if the interval for both traps is above 0. It is (2.6%), so the condition is met. **We do not use the word without qualification**, because 97% of those cases fail. The rule should have asked for a minimum share of cases.

| Cases solved (%), unseen relations | Role-contrast | Name-sufficient | Ordinary | Public 568M | Adjacent-name rule |
|---|---|---|---|---|---|
| Active (seen pattern) | 99.8 | 0 | 0 | 36.8 | 100 |
| Passive (seen pattern) | 97.8 | 0 | 0 | 31.0 | 100 |
| Coordinated | 99.2 | 0 | 0 | 20.5 | 100 |
| Participle | 97.1 | 0 | 0 | 7.2 | 100 |
| Fronted (trap) | 89.2 | 0 | 0 | 30.0 | 100 |
| **Appositive (trap)** | **2.8** | 0 | 0 | 0.8 | **0** |

*Adjacent-name rule* ([exploratory](results/shortcut.txt), written after the results): take the name just before the asked active verb, or just after "<verb> by". It solves every pattern that the model solves and none of the appositive cases ("A, a friend of B, founded X"). There the model wins 47.1% of single comparisons [43.8, 50.3], and 31% to 59% by seed. So it does not simply follow the rule, which would give 0%. It has no working solution when another name stands between the person and the verb. A shortcut of this kind is not excluded for the other patterns. The rules registered in advance did not include it.

## Rank (descriptive)

Share of the test 1 gain kept when role-contrast − name-sufficient is truncated:

| Rank | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| Share (%) | 6 | 52 [44, 59] | **87 [82, 92]** | 96 | 99 | 99 |

Rank 4 is the smallest tested rank that keeps 80%. Random matrices of the same rank and norm keep 0%.

## Levels

| Model | Natural top-1 | Without the earlier passage | Recall@5 |
|---|---|---|---|
| Start (Sel-HotpotQA) | 12.6 | 28.9 | 12.9 |
| Ordinary | 53.4 | 48.8 | 85.6 |
| Name-sufficient | 51.0 | 48.1 | 83.8 |
| Role-contrast | 48.0 | 44.3 | 83.7 |
| Public 568M | 41.5 | 34.2 | |

- Role-contrast is 5.4 points below ordinary on natural steps [−8.8, −2.1] (descriptive).
- Name-sufficient loses about as much recall as role-contrast. The constructed pairs themselves, and not the contrast, may cause that loss.
- The public model is 25 times larger, solves 14.6% of the unseen cases, and was not tuned on our data.

## Limits

- The constructed sentences are simple. Success there does not show that the model reads relations in natural text.
- The natural steps are chosen by titles and may not need the relation. The result does not separate *not learned for natural text* from *not needed*.
- The negatives of role-contrast are harder, so natural accuracy may fall because the model learned to reject named people.
- One architecture, English, one amount of contrasts.

**Priors.** Test 1 supported 70% (happened). Both traps above 0 40% (happened, barely). Test 2 supported 15% (did not). No harm 80% (**not shown**). Rank 4 or more 55% (happened).

## Checks and deviations

- `raw.jsonl` has SHA-256 8585d3bc64c1631df1556d362eaeec09c242f9553a8f3ee88c523c96dae98fda, as printed by Kaggle. The registered analysis run again locally gives the same numbers.
- The run used Kaggle and two GPUs instead of Colab and one ([deviations](PROTOCOL.md#deviations)). torch was 2.11.0.
