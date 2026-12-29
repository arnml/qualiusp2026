# Proposed claims for the qualification text

**Proposal of 2026-12-28. The axis below was chosen by the author; the wording awaits their review. `quali/` does not follow it yet.** Numbers come from the experiment reports. No new fit is needed.

## Axis

**What does iterative training teach a selector, and what does a low-rank graft keep of it?**

This replaces "does iterative selection improve retrieval?". Retrieval gains stay in the text as secondary results.

## Claims

### A. What the training teaches

| # | Claim | Support | Status |
|---|---|---|---|
| A1 | With correct passages supplied, most of the accuracy change from evidence-conditioned training is the repair of harm caused by the longer input | exp21, final-support top-1: 67% [56, 77] | exploratory |
| A2 | Much of the recall gap needs no useful evidence: training with another question's passages closes about half of it | exp19: 54.7% [43.7, 65.9] | secondary, one dataset |
| A3 | Correct passages still help beyond the format of the input | exp19: +19.3 [14.4, 24.4] over the mismatched control, partly because evidence hurts that control | registered, supported |
| A4 | Bridge names alone reproduce a substantial part of the benefit | exp19, exp21 | exploratory |
| A5 | Use of the requested relation is not shown on natural passages | exp19: role accuracy 57.6% against 58.9% for the mismatched control | supported as a limit |
| A6 | Contrasting examples teach the role in simple constructed sentences, not in every pattern and with no natural benefit | exp20: +72.1; one pattern 2.8%; natural top-1 −3.0 | registered |

### B. What the graft keeps

| # | Claim | Support | Status |
|---|---|---|---|
| B1 | A rank-2 update recovers most of the iterative recall gap | exp12: 86.8%; exp16 and exp17: 97.1% and 89.5% | registered; as now |
| B2 | A high recovery does not show use of the evidence: a selector that ignored the passages would close a similar share | one-shot recall of the control ([recovery summary](../experiments/reviews/recovery_summary.txt); results chapter, ignoring selector) | supported |
| B3 | **Recovering the gap is not transferring the benefit** | exp21, table below | the size of the benefit share is uncertain |
| B4 | A larger rank also carries the benefit: rank 16 exceeds the harmless level by 13.4 points | exp21; smallest tested rank within 3 points of the full model: 8 | registered, supported |

### C. How sure we can be

| # | Claim | Support | Status |
|---|---|---|---|
| C1 | Treating questions that share subquestions as independent can overstate certainty | exp23, reanalysis: the same exp13 estimate of +5.5 has [0.7, 10.2] by question and [−1.8, 13.3] by linked group | one case |
| C2 | Whether the graft keeps the four-hop gain is not established; the gain itself is not reliable by linked group | exp23 | registered, open |

### Other intervals, recomputed by linked group

Exploratory, 95%, MuSiQue only ([script](../experiments/reviews/linked_group_intervals.py), [output](../experiments/reviews/linked_group_intervals.txt)). `quali/` still shows the intervals by question.

| Estimate | By question, as in the text | By linked group | Reading |
|---|---|---|---|
| Answer F1, ≥3 hops (exp15, primary) | +0.076 [0.041, 0.112] | [0.017, 0.144] | holds, wider |
| Answer F1, ≥3 hops, ranker order | +0.057 [0.019, 0.095] | [−0.004, 0.124] | **no longer above zero** |
| Answer F1, all questions | +0.038 [0.012, 0.064] | [0.003, 0.076] | holds, barely |
| Recall, 1,017 development questions | +0.052 [0.022, 0.083] | [0.005, 0.098] | holds, barely |
| Recall, three hops | +0.078 [0.022, 0.134] | [−0.009, 0.166] | **no longer above zero** |
| Recall, four hops | +0.139 [0.042, 0.229] | [−0.018, 0.303] | **no longer above zero** |
| Always iterative − one-shot (exp14) | +0.022 [0.004, 0.041] | [0.000, 0.045] | at the limit |
| Benefit router − one-shot (exp14), local refit | +0.023 [0.012, 0.035] | [0.009, 0.037] | holds |
| Adaptive stopping, tokens at recall 0.95 (exp10) | −244 [−295, −194] | [−308, −180] | holds |
| Graft recovery (exp12) | 86.8% [77.8, 95.8] | [77.9, 96.6] | unchanged |

- The router's registered +0.027 [0.016, 0.039] came from a fit that does not reproduce locally (see the exp14 README), so its group interval is for the local refit.
- The p-values in the text also treat questions as independent.
- Not recomputed: 2WikiMultiHopQA and HotpotQA (no subquestion identifiers), the two-hop difference at gold+1, and the earlier audit subsets. Experiment 18 has no linked questions; experiments 19, 21 and 23 already resample groups.

## B3: two measures of the same graft

Final-support top-1 with correct passages, exp21. The gap runs from the question-only selector (36.5) to the full model (78.8). The benefit is what exceeds the harmless level (64.7, question-only selector without the passages). [Intervals for some shares](../experiments/exp21_benefit_by_rank/results/names_and_shares.txt): at rank 2, 85.5% [81.7, 89.1] of the gap and 56% [30, 71] of the benefit; at rank 16, 95% [90, 98] of the benefit.

| Model | Accuracy | Share of the gap (%) | Share of the benefit (%) |
|---|---|---|---|
| Rank 1 | 65.9 | 70 | 8 |
| Rank 2 | 72.6 | 85 | 56 |
| Rank 4 | 75.1 | 91 | 74 |
| Rank 16 | 78.1 | 98 | 95 |
| Full | 78.8 | 100 | 100 |

- On the exp19 questions the rank-2 benefit was +1.2 [−4.5, 6.9] against +7.9 for the full model. The two sets were not compared by a test.
- That a recovery measure depends on its baseline is known. The claim is about this case, not the principle.

## Secondary results

Four-hop recall, answer F1, the router, adaptive stopping and the token savings.

## Future work: making the benefit depend on the evidence

Not run. The [draft pilot](../experiments/exp24_content_dependence/PROTOCOL.md) was [rejected in review](../experiments/reviews/exp24_prerun_codex.md). A test where the earlier passage alone decides the winner has [no natural cases with the full question](../experiments/exp24_content_dependence/reversal_counts.txt). With the subquestion as the query it has 65 pairs on the exp19 questions, 59 of them solvable in principle by matching the bridge name, and it is a different task.

## Related work: what the text is missing

SwitchIR (direction reversal, related to exp20) is already described.

- [Grounded-Bridge Reranking](https://arxiv.org/abs/2612.06892) already compares the right bridge entity with another question's bridge, matched in length, type and frequency (MuSiQue, last-hop top-5: 54.2 none, 74.6 right, 51.3 other). It does so at inference with a fixed, already trained cross-encoder, on the 768 recoverable questions. The text cites the paper and does not mention the control.
- [Shortcuts in the Tail](https://arxiv.org/abs/2606.07596): truncating the SVD of a fine-tuning update reduces shortcut reliance with under 2 points of accuracy loss in the settings tested. A direct neighbour of the graft; here truncation keeps the repair first.
- [Grading the wrong-user control](https://arxiv.org/abs/2611.09609): a swapped history also changes the topic. The same applies to our mismatched passages, so the control should be read as "off-topic and wrong".

Read on arXiv on 2026-12-28, long pages only in part. The search was short, not a systematic review.
