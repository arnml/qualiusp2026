# Experiment 38: why does a decoy beat the next evidence passage?

**Registered 2027-01-01, by the commit that adds this line, before any run on a GPU.**

Inference only, with the checkpoints of exp19, no training. A **decoy** is a passage that is no evidence and already
contains the bridge name (exp37's definition and questions). The saved picks of exp37 were already read without
registration (the iterative selector picks a decoy far more often than another wrong passage) and all questions were
scored before, so this is a **diagnosis, not a confirmation**.

## Names: a 2x2 on exp37's 744 decoy questions

| Condition | Name in the supporting passages and question | Name in the decoys |
|---|---|---|
| original | bridge | bridge |
| rename_all | control | control |
| rename_decoys | bridge | control |
| rename_supports | control | bridge |

Bridge and control names are exp37's. Sel-Evidence iterative, Sel-Question one shot and Sel-Evidence's first step (same
weights, no pick in the query), seeds 0 to 2, k = number of supports, exp26's truncation.

**Primary:** iterative selector, exact set, mean of the two mismatched conditions minus mean of the two matched ones, per
question, mean of three seeds. 95% intervals from 10,000 bootstrap draws over linked groups (seed 38).

| Result | Decision |
|---|---|
| contrast at least **5 points**, its lower limit above 0, **and** lower limit of [rename_decoys minus original] above 0 | **supported** |
| upper limit of the contrast below 5 points | **rejected** at this size |
| otherwise | **inconclusive** |

It is computed with the linked groups of exp37 (built over its eligible questions, so they can link through questions that
are not among the 744) and with groups over the whole file. If the two differ, it is inconclusive.

**Attribution to the picks:** the contrast minus that of the first step. Only a lower limit above 0 under both groupings
says that part of the effect comes from the earlier picks.

**Validity.** original and rename_all must give, as sets, the picks exp37 saved (iterative, one shot and first step) on all
but 0.5% of the questions, for every model and seed. original is checked before any edit of that model and seed, and the
first failure stops the run. A void run reports no contrast and no mark.

**Secondary, Holm over four p values** (group sign flips, 100,000): the contrast minus the first step's; the first step's;
the one-shot selector's; how often a decoy is picked, matched minus mismatched, iterative.

## Coverage: the 1,000 training questions

exp12's `train.py` drew 6 random non-supports per question and step from a fixed seed, so which decoys were negatives is
known, and was assigned at random. At the step that needs the bridge, with the correct earlier passages in the query
(question alone for Sel-Question): how often the next support outscores each non-support, mean of three seeds, each
question once per category, weighted to the hop mix of the 744. 95% intervals over linked groups.

**Described only, no mark and no interval:** per model, "coverage" (decoys drawn at that step minus decoys never drawn
for that question) and "generalisation" (training decoys never drawn minus decoys of the 744 new questions), with the
number of questions on each side. Neither compares like with like: which side a question falls on depends on how many
decoys and steps it has (on four hops, 24 questions have a drawn decoy, 5 a never-drawn one and 4 both), and the new
questions are another set (409 of the 744 share a linked group with a fitted one). They support no sentence and no choice
of next step; that needs a training experiment with the sampling controlled.

## What each outcome allows us to say

| Primary | Attribution | Sentence |
|---|---|---|
| supported | positive | Decoys that share the chain's name cost the iterative selector more than decoys that do not, under these renames, and part of it comes from the earlier picks |
| supported | not shown | The same, with no evidence that it comes from the earlier picks |
| rejected | any | The 2x2 contrast is below 5 points. This does not rule out a gain from renaming the decoys alone, which is reported beside it |
| inconclusive | any | Neither |
| void or incomplete | | Nothing |

No outcome shows that a selector ignores or
reads the relation, or that the name is the only reason decoys win.

## Described, no mark

Every condition; decoy picks; slices by hops, without any word of the bridge left after renaming, and without a decoy that
shares a support's title; per seed; the error of the gold passage on drawn decoys; the difference in coverage between
decoys and other non-supports; drawn-at-another-step and text never in any training pair; exact set of the free selectors
on training and new questions.

## Limits stated before the run

- Renaming changes more than a shared name: titles, token counts, other shared words, and the coherence of a passage. The
  2x2 cancels what is additive across the two sides, and set selection need not be additive. There is no placebo rename of
  another name in the same decoys.
- Surnames, acronyms and pronouns survive a rename (the review counts a bridge word left in 180 of 744 later supports).
- rename_all alone cost the one-shot selector 4.4 points in exp37.
- A decoy may be a valid alternative or the bridge's own article.
- Coverage has few units: about a third of 1,000 questions have a decoy, fewer have one of each kind. "Never drawn" is for
  that question; the same text can appear elsewhere in training.
- The guessed standard error of the primary is 1.5 to 2 points: a true effect of 5 passes about half of the time.
- One checkpoint family, one epoch on 1,000 questions; three seeds held fixed.

## What was changed after the reviews

A draft from the study page, then two Codex reviews (`../reviews/exp38_prerun_codex.md`), both ending "change the marks
first". Approved by the author before registration: the condition on rename_decoys minus original; the narrower sentences,
including the one for "rejected"; no arm moving a real sentence into a wrong passage (it compared two sentences that
differ in subject and facts); no marks on coverage and generalisation.

## Budget and run

One Kaggle T4. **Estimated under 40 minutes, not measured** (exp37 took 38). Smoke first, in a copy with `SMOKE = True` and
another kernel id (no decision, parity reported but not gating); then `kaggle kernels push -p .`. Each finished model and
seed is written at once; a re-run with the earlier output attached reuses them. `python -B test_code.py` checks the code on
invented questions with tiny random models. `python exp38_kaggle.py --analyze <folder>` recomputes the results.
