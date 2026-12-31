# Experiment 34: can a wrong later pick be repaired without training?

Written 2026-12-31, before any rescoring; revised the same day after the
Codex review (`../reviews/exp34_prerun_codex.md`), still before any rescoring. exp33 found 14.9 points of room after wrong later picks, on other rankings. The
numbers below have not been computed on the rankings used here.

## Question

A proposed fix lets the selector go back: find the wrong passage among its picks, drop it and pick again. Two things must
hold: (1) with the wrong passage dropped, the selector then finds the missing ones; (2) the selector can tell which pick
is wrong.

## Setup

- Selector: Sel-Evidence of exp09 (`exp09_iterative_rerank/models/m1_iter`), the only evidence-conditioned selector with
  weights on this machine. No training.
- Questions: the saved M1-iter rankings of exp10, `holdout` (1,000) and `test` (400), 2 or 3 supports (k). The selector
  was not trained on them. This differs from exp33, which used the exp14 selector on `b_eval`.
- **Cases:** first pick correct, the k picks are not the k supports, and one more pick (k+1) does not complete them.

## Measures

1. **Repair, with the wrong pick named by the labels.** Keep the correct picks before the first wrong one. Remove that
   wrong passage from the candidates. Pick greedily until k passages are held. *Recovered* = those k are the supports. One
   repair per question. Before the removal, the wrong passage was not yet in the query, so the first new pick is the
   selector's second choice at that step.
2. **Spotting the wrong pick.** On every question whose k picks are not the supports (first pick wrong included), score
   each pick as the candidate, with the question and the other k−1 picks (in pick order) as the query. Per question: the
   share of (wrong, correct) pairs where the wrong one scores lower, ties one half; questions with no correct pick have
   no pair and are left out. **AUC** = the mean over questions. The **position-only baseline** says a later pick is
   worse, without reading anything.

## Pass marks, fixed now

- Repair: recovered questions are **at least 5.0 points of all** questions with 2 or 3 supports (not only of the cases).
- Spotting: **AUC at least 0.75 and above the position-only baseline**.
- Each mark must hold pooled and on `test` alone (no sub-question shared with the training questions).
- Both marks must pass to keep the fix. A failed repair mark means the fix is dropped for this selector.

Descriptive, not deciding: 2 and 3 supports separately; holdout and test separately; the share of cases whose first new
pick is a support; recovered when the dropped pick is the one the score ranks lowest; AUC pooled over all picks; 95%
intervals by bootstrap over questions.

## Check

At the step of the first wrong pick, the rescoring must choose the same passage as the saved ranking in at least 99% of
cases. Otherwise nothing is read.

## Limits

The repair uses the labels, so it is a best case for dropping and picking again: a real fix must also find the wrong pick
and must not break correct answers, which this does not measure. One small selector, 20 candidates.

Prior: repair passes 40%, spotting passes 25%.
