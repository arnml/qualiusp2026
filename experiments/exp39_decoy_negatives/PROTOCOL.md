# Experiment 39: does training on the decoys remove their effect?

**Registered 2027-01-01, by the commit that adds this line, before any fit or score.** The author approved the marks as
drafted, after a [Codex pre-run review](../reviews/exp39_prerun_codex.md) of the first draft that ended "change the marks
first".

## Question

[Exp38](../exp38_decoy_names/README.md) found that decoys that share the chain's name cost the iterative selector more
than decoys that do not, under its renames. A **decoy** is a passage that is no evidence and already contains the bridge name. In training,
6 non-supports are drawn at random per question and step, so a decoy is a negative only by chance. If every decoy is a
negative, does the iterative selector pick more exact sets on questions that have one, **more than when the same number of
negatives is chosen by shared words instead**, and without losing on questions that have none?

This is the plain fix. A later method has to be compared with it.

## Arms

Exp12's recipe, as in exp19: start at the HotpotQA selector (A1), the same 1,000 MuSiQue training questions, 18,101
pairs in the same order, one epoch. The three arms differ **only in which non-supports fill some negative places**.

| Arm | Negatives at a step |
|---|---|
| **random** | the 6 random draws of exp12 (today's recipe) |
| **decoy** | the same, with every decoy of that step put in |
| **hard, no bridge** | the same, with as many other non-supports put in, chosen by words shared with the query |

- **Decoy of a step:** step *t* has the annotated earlier passages in the query. Its bridges are the answers of earlier
  subquestions that the subquestion of step *t*, or a later one, refers to. A decoy is a non-support that contains one of
  them, by exp37's whole-word match. Step 0 has no bridge and is the same in all arms.
- **Replacement:** drawn decoys stay. Further decoys, by passage position, take the places of drawn non-decoys, from the
  last place backwards, until the step has 6 decoy negatives or no decoy is left. Call the number of places changed *m*.
  The third arm changes **the same *m* places**, putting in the non-supports that share the most distinct words of four or
  more characters with the query, among those neither drawn nor decoys (ties by position). If a step has fewer such
  passages than places to change, both arms change only that many (2 steps). Positives, queries, number of pairs and order
  never change.
- **Same passages in both modes:** the words are counted against the iterative query, and the one-shot fits use the same
  passage positions.

Counted on the training questions, before any fit (a text count, no model):

| | |
|---|---|
| Questions with a decoy at some step | 405 of 1,000 |
| Steps with a decoy | 484 of 2,338 |
| Decoy places (decoy and step) | 1,138 |
| Already drawn as negatives | 412 (36%) |
| Steps with more than 6 decoys | 24 |
| Places changed by the decoy arm | 626 of 18,101 pairs (3.5%) |
| Decoys among the negatives, random arm to decoy arm | 2.9% to 7.4% |

Each arm is fitted as **Sel-Evidence iterative** (picked passages in the query) and as **Sel-Question one shot** (question
alone, exp12's control mode), with seeds 0 to 4: 30 fits. All are fitted in one environment, the random arm included.

## Evaluation

The questions of exp37: **744** with a decoy by exp37's definition (the selected link of the chain), and, for the guard,
the **1,318** with no decoy under either that definition or the training rule (158 of exp37's 1,476 have one under the
training rule). None shares a subquestion with the training questions, but 409 of the 744 are in a linked group with one.

**All of them were scored before**, so this is a screen and not a confirmation. Of the 2,220 usable questions of exp37,
**98 were still listed in the reserve left by exp21** (26 with a decoy). exp37 and exp38 already scored them, and this
protocol retires them: the reserve goes from 529 to 431 ([retired.json](retired.json)).

Exact evidence set, k = number of supports, exp26's truncation, text as written. On the 744 also the three renamed
conditions of exp38, and the Sel-Evidence first step (top k with no pick in the query) of the same fits.

## Primary

Sel-Evidence iterative, the 744, text as written: **decoy arm minus hard-no-bridge arm**, mean of five seeds per question,
every question with equal weight. 95% intervals from 10,000 draws that resample linked groups and, separately, seed
indices, the same draw for every arm and cell (bootstrap seed 39). A missing fit or score makes the run incomplete, with
no mark.

| Result | Decision |
|---|---|
| estimate at least **3 points**, lower limit above 0, lower limit of [decoy minus random] above 0, **and** on the 1,318 guard questions the lower limit of [decoy minus random] above **−2 points** | **supported** |
| upper limit of decoy minus hard-no-bridge below 3 points | **rejected**: no 3-point advantage over this control at this dose |
| the three gain conditions hold and the **upper** limit of the guard contrast is below 0 | **trade**: both numbers are reported |
| otherwise, including a gain with the guard unresolved | **inconclusive** |

The linked groups are those of exp37, and also groups over the whole file. Both must give the same decision, or it is
inconclusive.

## Secondary, Holm over four

Each is a two-sided test of zero by sign flips over linked groups (100,000), on the seed-averaged difference per question.

| Estimate | Reads as |
|---|---|
| [rename_decoys minus original], decoy arm minus random arm | whether renaming the decoys gives back less after training |
| share of the 744 with a decoy among the k picks, decoy minus hard-no-bridge | whether fewer decoys are picked |
| one shot: decoy minus hard-no-bridge on the 744 | what the change does without earlier passages in training |
| iterative minus first step of the same fits, decoy minus random | whether the change acts through the earlier picks |

Reported with no mark: every arm and condition, with all four name cells; exp38's 2x2 contrast; errors that are not decoys;
the next support against the decoy with the annotated earlier passages in the query; the pick at which a decoy first
enters; hops; per seed; recall@5; the primary on the questions in no linked group with training, on those whose supports
appear in no training pair, on those whose decoys are not added as training negatives, and without the largest whole-file
group (127 of the 744).

## Validity

- The random arm's pairs are, one by one, those of exp12's `train.examples` in both modes (checked before any fit).
- The other two arms differ from it only in the replaced places, with the same count *m* at every step. The three pair
  lists are hashed and saved before fitting.
- Scorer: exp19's Sel-Evidence checkpoint of seed 0, scored again by this run's code on the 744, gives exp38's saved picks
  on all but 0.5% of the questions. The new random arm is a refit: its score against exp38's 38.8 is reported, not gated.
- Every arm, mode and seed has its fit and all its scores, each tied to the run's manifest. Smoke runs use fitting
  questions only.

## What each outcome allows us to say

| Primary | Sentence |
|---|---|
| supported | Putting the decoys among the negatives raises exact sets on decoy questions more than the shared-word control does, at this size of training |
| rejected | At this dose (3.5% of the pairs, 1,000 questions, one epoch) it does not gain 3 points over the shared-word control. This says nothing about its gain over random negatives, nor that training cannot remove the effect |
| trade | It gains on decoy questions and loses on the guard questions |
| inconclusive | Neither |

No outcome shows that a selector uses the relation between passages.

## Limits stated before the run

- One dose and one control. A gain could come from another difference between the passages the two rules pick (shared
  title, topic, length); the shared-word control does not match them.
- A decoy may be a valid alternative, or the bridge's own article; training it as a negative can hurt.
- The decoy rule needs the annotated chain. It is a diagnostic training change, not a method for data without it.
- Word matching misses surnames, acronyms and pronouns.
- Training uses the annotated earlier passages; the free run can miss them, so a better next-step score may not change the
  exact set.
- Related material reaches the 744 (linked groups, and some passages in training pairs); the disjoint slices show how much.
- Fewer decoys picked does not by itself show that the model learned to resist them.
- Standard error of the primary: a guess of 1.5 points, not computed. At that value a true gain of 3 passes the first
  condition about half of the time, and the whole rule less often.
- Five seeds say little about seed variation. One dataset, one encoder size.

## Priors (author's assistant, before any fit)

The primary is supported: 20%. A gain of 0 to 3 points is the most likely. Fewer decoys picked than in the hard-no-bridge
arm: 75%.

## Budget

One T4. **Estimated, not measured:** about 2 hours of fits (exp19 took 4.9 min per iterative fit and 2.9 per one-shot
fit) and 2 to 4 hours of scoring. A smoke run measures it first: a copy with `SMOKE = True` and another kernel id, on 40
fitting questions. Then `kaggle kernels push -p .`. Each finished arm, selector and seed is written at once; a re-run with
the earlier output attached reuses them. `python -B test_code.py --real` checks the code. `python exp39_kaggle.py --analyze
<folder>` recomputes the results.

Two details of the code: for recall@5 the iterative selector takes five greedy picks on the text as written, and its first
k are the k picks of the exact set; `pairs`, `cohorts` and the retired questions were checked on the real file, on CPU,
before registration. No fit or score was made.

## Amendment 1 (2027-01-01, after registration, before any fit or score)

A question from the literature review: why not train on every wrong passage? (MECS, CIKM 2026, appears from its appendix to
do nearly that; this reading is an inference.) Approved by the author. **A fourth arm, "all": at every step every
non-support is a negative**, with the same positives, queries, recipe, seeds and scoring, in both modes (10 more fits).

**It has no mark and no part in any mark, test or validity check.** Reported: its results beside the other arms, and, per
selector, [all minus random] and [decoy minus all] on the 744 and [all minus random] on the guard, with intervals. The
three marked arms are fitted first; if the fourth is incomplete, the marks stand.

Its limit: it has about 2.5 times as many pairs and steps and a lower share of positives, so a difference from the other
arms cannot be put down to the decoys. Estimated, not measured: 1.5 to 3 more hours of T4.

No new fit starts after 10.5 hours of a session; a second session reuses the finished ones.

## Amendment 2 (2027-01-01, before any full-run score)

Approved by the author. **Described only, no mark:** the results split by how many gold passages of a question have a
title that does not occur in the question ("unnamed"), by exp37's whole-word match on the full title. For each count, on
the 744 and on the guard: questions and their hops, exact sets of every arm (iterative, text as written), [decoy minus
hard] and [decoy minus random] with intervals. The idea of the split is credited to arXiv 2612.35738; that paper was not
read for this amendment, and its definition may differ. The count goes with the number of hops, and a title with a
qualifier such as "(film)" counts as unnamed unless the question has all of it.

## Decided by the author before registration

The 98 scored questions leave the reserve; 1,000 training questions; margins of 3 and 2 points; the shared-word arm stays.
