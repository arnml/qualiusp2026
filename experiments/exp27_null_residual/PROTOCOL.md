# Experiment 27: screening of a null-on-wrong-evidence residual 

Registered by the commit of this folder, after a [Codex pre-run review](../reviews/exp27_prerun_codex.md).

## Question

Is there hope for a method of our own: the question-only selector, frozen, plus a correction that reads the question,
the earlier passages and the candidate, and is trained to be **zero when the earlier passages are wrong**?

    score(q, earlier, c) = s_Q(q, c) + delta(q, earlier, c)        (first step: s_Q alone)

This is a screening. Its questions were all scored before, so it confirms nothing.

## Known ingredients

Fitting a residual on a frozen model and training a model to ignore irrelevant context both exist. A quick search on
2026-12-30 found no work applying the two together to next-passage selection; this is not a claim of novelty.

## Data

- Evaluation: the 1,156 questions and 186 linked groups of exp25 (3 and 4 hops).
- Training: 2,000 MuSiQue training questions that were not fitted or scored before (in any earlier split, exp20 and
  exp21 included) and share no subquestion with the evaluation or the tuning set: the 3- and 4-hop ones available,
  filled with 2-hop ones. The frozen selector was not fitted on them. Some share subquestions with its 1,000 fitted
  questions.
- Rule tuning: 100 further questions with 3 or 4 hops and 100 with 2, from the same pool.

## Systems (seeds 0 to 2, all starting from Sel-Question of exp19)

Every system takes its **first pick from the frozen selector**, so only the later steps differ.

The four trained arms get the same items in the same order, with the same number of updates: for each later step of a
training question, the same candidates and labels once with the right prefix and once with a wrong one. Only the loss
differs.

| Name | Loss on a right prefix | Loss on a wrong prefix | Score |
|---|---|---|---|
| **residual** (ours) | labels, on s_Q + delta | delta² | s_Q + delta |
| residual_nopenalty | labels, on s_Q + delta | none | s_Q + delta |
| concat (ordinary iteration) | labels | none | concatenation |
| concat_wrong | labels | same labels | concatenation |
| rule | no training: s_Q + beta if the candidate's title occurs in a picked passage; beta (0 included) chosen on the tuning questions | | |
| q_only | no training: s_Q | | |
| e_iter | no training: Sel-Evidence of exp19, fitted on other questions | | |

A wrong prefix is, half of the time, non-supporting passages of the same question and, half, the earlier passages of
another training question. A passage in a wrong prefix is not a candidate with it. The delta starts as a copy of s_Q
with a zeroed output layer. The log reports how far the frozen scores are from the labels on the training items.

## Measures

- **exact**: the k greedy picks are the k supports (end to end, own earlier picks).
- **wrong**: at each later step, with non-supporting passages of the same question as prefix, is the top candidate a
  support still to be found? Mean over the later steps of a question. **right**: the same with the gold earlier
  passages, on the same candidates. Both also in a strict version (the next support only), reported.

## Decision (mean of three seeds, 95% bootstrap over linked groups, margin 3 points)

"Gains" means at least 3 points with the interval above 0.

**Positive** (worth pursuing) if all hold:
1. residual gains over rule and over q_only on exact;
2. residual is not worse than concat or concat_wrong on exact (lower limits above −3);
3. residual gains over both concat and concat_wrong on exact; or it does so on wrong **and** also gains over
   residual_nopenalty on wrong.

**Negative** if the point estimate of 1 is below 3, or residual is worse than concat or concat_wrong on exact by
more than 3 (upper limit), or the point estimates needed for 3 do not reach 3 on either route.

**Inconclusive** otherwise.

Reported without a decision: residual − residual_nopenalty (does the penalty matter), residual − e_iter, by hops and
seeds. Several contrasts, no correction: it is a screening.

## Budget

One Kaggle T4, estimated 4 to 7 hours (from the smoke run's speed; uncertain). The smoke runs checked the code on 24
training and 12 evaluation questions; their log printed accuracies on those 12, which decide nothing and changed no
rule. The frozen scores were off their labels by more than 0.1 on 22% of the training items there, so the correction
has limited signal to learn from.
