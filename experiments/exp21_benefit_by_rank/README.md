# Experiment 21: at what rank does a graft carry the benefit of evidence?

[Protocol](PROTOCOL.md) registered at 4f2fd60 before any score, after an [adversarial review](../reviews/exp21_prerun_codex.md). Run on 2026-12-24 on one Kaggle T4 (3 h 22 min), script [exp21_kaggle.py](kaggle/exp21_kaggle.py). 870 MuSiQue questions in 293 linked groups, three seeds, no training.

## Result

All three registered tests are supported, each with its interval above 3 points. Top-1 accuracy at the final support, correct earlier passages supplied, 95% intervals.

| Test | Difference in points | Seeds | Decision |
|---|---|---|---|
| 1. Rank 2 − full model | −6.1 [−7.7, −4.6] | −5.9, −6.7, −5.9 | supported |
| 2. Rank 16 − rank 2 | +5.4 [4.0, 7.0] | +4.9, +6.2, +5.2 | supported |
| 2. Rank 16 − rank 2 plus random | +5.5 [4.0, 7.0] | +4.9, +6.1, +5.4 | condition met |
| 3. Rank 16 − harmless level | +13.4 [8.6, 18.3] | +13.9, +13.9, +12.3 | supported |

**Registered conclusion: rank 2 is compact for repair. A graft of rank 16 also carries a benefit.** The random directions add nothing to rank 2 (72.6% against 72.6%), so the gain needs the learned components 3 to 16.

| Model (%) | Correct passages | Over the harmless level (64.7) | Names only | No prefix | Iterative recall@5 |
|---|---|---|---|---|---|
| Control (Sel-Question) | 36.5 | −28.2 | 72.7 | 64.7 | 59.2 |
| Rank 1 | 65.9 | +1.2 [−3.8, 6.2] | 76.1 | 63.5 | 83.8 |
| Rank 2 | 72.6 | +7.9 [2.9, 13.1] | 77.5 | 62.3 | 86.4 |
| Rank 4 | 75.1 | +10.4 [5.5, 15.5] | 76.9 | 61.6 | 86.9 |
| Rank 8 | 76.9 | +12.2 [7.3, 17.2] | 76.5 | 60.9 | 87.3 |
| Rank 16 | 78.1 | +13.4 [8.6, 18.3] | 76.2 | 60.7 | 88.1 |
| Rank 32 | 78.4 | +13.7 [8.9, 18.6] | 76.1 | 60.3 | |
| Rank 64 | 78.6 | +13.9 [9.2, 18.8] | 76.0 | 60.2 | |
| Full (Sel-Evidence) | 78.8 | +14.1 [9.3, 19.0] | 75.8 | 60.0 | 88.7 |
| Rank 2 plus random (5 draws) | 72.6 | +7.9 [2.8, 13.1] | 77.6 | 62.3 | |
| Full without the top 2 | 60.2 | −4.5 [−9.5, 0.4] | 70.2 | 61.9 | |

One-shot recall@5 of the control is 85.2.

- **Smallest rank within 3 points of the full model: 8.**
- **Compactness on reserved questions:** rank 2 recovers 92.2% [86.9, 97.1] of the recall gap. Not rejected.
- **Accuracy recovery at rank 2:** 85.5% [81.7, 89.1]. Here it is lower than recall recovery, by 6.7 points [1.1, 12.4]. Exp18 and exp19 did not show this reliably. The two measures differ in more than the use of evidence, and the comparison is secondary.

## Limits

- **Repair still dominates.** The full update moves accuracy by 42.3 points and 28.2 of them repair harm (67% [56, 77]). At rank 2 the share is 78% [65, 92] ([exploratory](results/names_and_shares.txt)).
- **Exp19 suggested that rank 2 has almost no benefit** (+1.2 [−4.5, 6.9]). Here it has some (+7.9 [2.9, 13.1]), about 56% of the full benefit. The intervals overlap, and this set has fewer three-hop questions (15% against 43%), where the benefit of rank 2 is small (+1.7).
- **Names explain much of the benefit** (exploratory). The control itself gains 8.0 points [3.5, 12.7] when it receives only the bridge names. With full passages, rank 2 equals that level (−0.1 [−4.0, 3.9]) and rank 16 exceeds it by 5.4 [1.2, 9.5]. For rank 16, full passages are not reliably better than names (+1.9 [−1.5, 5.2]). **A benefit is therefore not evidence that the relation is used.**
- **The correct passages are supplied.** In iterative selection, rank 16 exceeds one-shot selection by 2.8 points of recall@5 [−0.5, 6.2], which is not reliable. The full model gains 3.4 [0.2, 6.8].
- One architecture, one dataset, three updates that share data and starting model.

**Priors.** Test 1 expected with 95%, test 2 with 65%, test 3 with 45%, and rank 8 or 16. All happened. Test 3 did better than expected because the full benefit is larger on these questions (14.1 points, 7.9 in exp19).

## Checks and deviations

- `raw.jsonl` has SHA-256 5d7913672ec4190962510445ac5625deb8350c64fd1b9fff98ffeb008d16e25e, as printed by Kaggle. The registered analysis run again locally gives identical numbers.
- The run moved from Colab to Kaggle and all 45 records were scored there in one session ([deviations](PROTOCOL.md#deviations)). torch was 2.11.0, against 2.14.1 in exp19.
- **Not done yet:** the comparison with the 16 records that Colab scored before it stopped. They are on the author's Drive and nobody has read them.
