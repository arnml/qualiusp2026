# Experiment 21: at what rank does a graft carry the benefit of evidence, and not only the repair? (registered before scoring)

## Why

The control was trained without earlier passages. It is hurt when it receives them. In exp19 it reached 69.8% at the final support with no prefix and 35.7% with the correct earlier passages. We call the first value the **harmless level**. The full update moves the control from 35.7% to 77.8%. Most of that change repairs the harm, and only the last 7.9 points are a **benefit** over the harmless level. The rank-2 graft reached 71.0%, a benefit of 1.2 points.

A recovery of about 85% can therefore contain almost none of the benefit. This is partly arithmetic. If a truncation loses a fixed share of a 42-point change, the loss falls on a 7.9-point benefit. **We do not claim that rank 2 loses the use of evidence more than it loses recall.** On a common scale the exploratory values are 84% and 87%, and their difference is uncertain (2.8 points, 95% CI −3.7 to 9.5).

What is unknown is whether the missing benefit lies in the next few components, and so at what rank a graft becomes useful.

## Models and questions

The three pairs of exp19 (Sel-Question and Sel-Evidence, seeds 0–2), checked by hash. Nothing is trained. Grafts of ranks 1, 2, 4, 8, 16, 32 and 64 are added to Sel-Question. As before, biases and normalization take the full change, and so do the two matrices with a side of 1 or 2. Two controls:

- **Rank 2 plus random:** in each matrix, components 3–16 keep their singular values and get random directions, orthogonal to components 1 and 2. Five draws per seed, averaged.
- **Without the top 2:** the full change minus components 1 and 2 (descriptive).

870 MuSiQue questions that no model of this contrast has scored: 736 two-hop and 134 three-hop ([allocation.json](allocation.json)). They come from the exp19 reserve without the 264 exp20 questions, with at most five questions from each group linked by shared subquestions (293 groups, formed on the whole reserve). 529 questions stay reserved, some of them linked to these.

## Measures

Top-1 accuracy at the final support, with the correct earlier passages, no prefix, or the bridge names only. Iterative recall@5 for both endpoints and ranks 1 to 16. One-shot recall@5 for Sel-Question. The 95% intervals resample the 293 groups (10,000 draws) after averaging seeds.

## Primary tests (95% intervals, fixed sequence)

Test 2 is confirmatory only if test 1 is supported, and test 3 only if both are. This keeps the overall error at 5% without a correction.

1. **Deficit at rank 2.** Accuracy with correct passages, rank 2 minus the full model. Expected negative.
2. **The smaller components carry accuracy.** Rank 16 minus rank 2, expected positive. It must also exceed rank 2 plus random (lower bound above 0), or the result is inconclusive.
3. **Benefit at rank 16.** Rank 16 with correct passages minus the harmless level. Expected positive.

Each difference gets one label. The margin is 3 points.

| Interval, in the expected direction | Label |
|---|---|
| Above 0, all three seeds agree | Supported: *above 3 points*, *below 3 points* or *size uncertain*, by where the interval lies |
| Not supported, upper limit below 3 points | Rejected as material |
| Anything else | Inconclusive |

| Outcome | Conclusion |
|---|---|
| 1, 2 and 3 supported | Rank 2 is compact for repair. A graft of rank 16 also carries a benefit |
| 1 and 2 supported, 3 not | The smaller components add accuracy, but no benefit over the harmless level is shown |
| 1 supported, 2 rejected | The missing part is spread beyond rank 16. The change is not low-rank in this respect |
| 1 rejected | The exploratory deficit was not robust. We withdraw it |

Support for test 1 alone would not show a special loss of evidence use, because proportional shrinkage predicts it.

## Secondary and descriptive

- **Compactness on reserved questions**, as announced in the qualification text: recall recovery of the rank-2 graft. Rejected if the upper limit of the 95% interval is below 80%.
- Accuracy recovery on the same scale, and its difference from recall recovery.
- The curve over ranks: benefit over the harmless level, gain over the model's own no-prefix accuracy, distance to the full model, results by hops, by seed and with names only, and recall against one-shot selection.
- The smallest rank from which all grafts are within 3 points of the full model (lower limit of the 95% interval). It describes this grid and is not a test.

## Precision and limits

From the exp19 outcomes, with the group sizes of this set and the correlation within groups, we expect standard errors of about 0.9 points for tests 1 and 2 and 2.3 points for test 3. At 80% power that detects about 2.7 points and 6.6 points. The full model gained 7.9 points over the harmless level in exp19, so **test 3 may well be inconclusive** even if rank 16 keeps most of the benefit.

The questions come from the MuSiQue training file, which no selector here was fitted on except for its own 1,000 questions. Questions that share a subquestion with those are excluded. The correct passages are supplied, so this is not a deployed gain. The three updates share the data and the starting model. One architecture.

## Priors

Test 1 supported 95%. Test 2 supported 65%. Test 3 supported 45%. Recall recovery at rank 2 not rejected 95%. Smallest rank within 3 points: 8 or 16.

## Budget

Free Colab T4, up to three hours, resumable. No training, no paid API. Results are read only when all 45 records exist. Hashes, versions and deviations are recorded.

## Review before running

The [adversarial review](../reviews/exp21_prerun_codex.md) (Codex, `gpt-6-sol`) read a first version and required five changes.

1. A direct test of the benefit: added as test 3.
2. Decision rules that overlapped: replaced by exclusive labels.
3. Questions linked to exp20: **followed in part.** Groups are now formed on the whole reserve before sampling. We kept groups that also contain exp20 questions. This protocol is registered before exp20 runs, no question is shared, and neither experiment selects anything for the other. Dropping those groups would raise the standard error of test 3 from 2.3 to 3.3 points.
4. A fairer random control: same singular values, orthogonal to the top two, five draws.
5. Resumed records are bound to the commit, questions, texts and model hashes, and duplicates are refused.

## Deviations

All of these were decided before any score was read.

- **2026-12-23: several sessions.** Colab's usage limits stopped the run twice, after 16 of the 45 records. Finished records are kept, and the run continues from them with the same commit, models and questions.
- **2026-12-23: a Kaggle version was prepared** ([kaggle/](kaggle/exp21_kaggle.py)), but has not been used. If it is, Kaggle scores **all 45 records again** and those are the results, whatever they show. The Colab records then only show how closely the two platforms agree. Records of the two platforms are never mixed.
- **2026-12-24:** the run stays on Colab for now.
- The budget rises from three to about four GPU hours.
