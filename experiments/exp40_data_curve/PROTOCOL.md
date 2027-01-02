# Experiment 40: how much does more training data give the iterative selector?

**Draft, not registered.** No code, fit or score exists. The author has to approve the marks first. Revised after a
[Codex pre-run review](../reviews/exp40_prerun_codex.md) of the first draft that ended "change the design first".

## Question

The iterative selector is trained on 1,000 MuSiQue questions; the training file has 19,938. With the same number of
training steps, do 4,000 different questions give more exact evidence sets than 1,000 questions seen four times? If so,
what does the whole file give, and what does a larger encoder give?

This builds a baseline. **Training on the whole file is common practice and not a new method.** It changes the regime of
the study (1,000 questions), which the author has to accept before stage 2.

## Data

- **Held out from all training:** 509 training questions, whole linked groups (111 groups of at most 50 questions) with
  no question linked to the 1,000 fitted ones, drawn with seed 40. Used only to set the stop threshold.
- **Training sets, nested:** the 1,000 questions of exp12 (721 of 2 hops, 220 of 3, 59 of 4), then further questions in
  a seeded order (seed 40) that keeps the same share of each number of hops, to 2,000 and 4,000; and all that remain
  (19,429).
- **Evaluation:** the MuSiQue-Ans dev file, all 2,417 questions (1,252 of 2 hops, 760 of 3, 405 of 4), 544 linked
  groups; 16 have fewer than 20 candidates. It shares no subquestion with the training file. 1,485 questions have a
  supporting paragraph that also occurs in the training file (the review found these texts only among the
  non-supports), so a larger training set shows the model more of them, as negatives. The other 932 are the
  **unexposed** questions. **Dev questions were scored by earlier experiments, so this is a screen and not a
  confirmation.**

## Recipe

Exp12's iterative recipe, as in exp19: start at the HotpotQA selector (A1, MiniLM-L6), 6 random non-supports per
question and step, binary cross-entropy, batch 16, AdamW 2e-5, linear warm-up and decay, greedy picks at inference.
Nothing is tuned on dev.

## Stage 1 (decides whether to go on)

| Arm | Questions | Updates | About |
|---|---|---|---|
| `1k` | 1,000 | one pass (1,132) | today's recipe, for reference |
| `1k repeated` | 1,000 | U, about four passes | **non-supports drawn anew at each pass**; the comparator |
| `2k` | 2,000 | U, about two passes | as above |
| `4k` | 4,000 | U, one pass | |

U is the number of updates of one pass over the 4,000 (about 4,530). The three arms at U updates have the same
learning-rate schedule. Seeds 0, 1, 2: 12 fits.

**Measure:** exact evidence set, k = number of supports (as in all earlier experiments), mean of the seeds, every
question with equal weight. 95% intervals from 10,000 draws that resample linked groups and, separately, seeds.

**Primary:** `4k` minus `1k repeated`: the same updates and the same kind of negatives; only the number of different
questions differs.

| Result | Decision |
|---|---|
| on all 2,417: estimate at least 3 points and lower limit above 0; **and** on the 932 unexposed: lower limit above 0 | go on to stage 2 |
| on all 2,417: upper limit below 3 points | stop: at this size, more questions are not worth 3 points over more passes |
| otherwise | inconclusive; no stage 2 without a new decision by the author |

**What this can decide.** From exp39's interval widths, the standard error on 2,417 questions should be near 1 point (a
rough figure, not computed). A true gain of 5 or more, or of 1 or less, is likely to be decided; a true gain near 3
passes the first condition about half of the time. All three fits use one draw of the added questions; how much another
draw would change the result is not measured.

## Stage 2 (described, no mark)

| Arm | Questions | Encoder | Negatives | Seeds |
|---|---|---|---|---|
| `all, 6 negatives` | 19,429 | MiniLM-L6 | 6 | 3 |
| `all, all negatives` | 19,429 | MiniLM-L6 | every non-support | 3 |
| `all, larger` | 19,429 | DeBERTa-v3-base, from its public checkpoint | 6 | 1 |

The larger encoder does not start from a HotpotQA selector and is trained in mixed precision, so its difference from
MiniLM-L6 is not an effect of size alone.

## Reported with no mark

- Exact sets by number of hops, and recall of the supports in k+1 picks.
- **Predicted set size:** greedy picking stops when the best score falls below a threshold chosen on the 500 held-out
  questions (at most 4 picks). Exact set under this rule.
- **Beside Beam Retrieval:** its published 77.37 (DeBERTa large, whole training file) is put beside our **k-given** exact
  set. The paper describes a threshold, but the released evaluator takes the number of hops from the question id
  (`test_model_tmp.py`, `get_retr_output`). Other differences are stated.
- `2k` and the shape of the curve; decoy questions of dev, by exp37's definition.

## Validity

- The `1k` pairs are, one by one, those of exp12's `train.examples`.
- The scoring code, on exp19's Sel-Evidence checkpoint of seed 0, gives exp38's saved picks on all but 0.5% of questions.
  Those are training-file questions: before registration, a saved dev ranking of an earlier experiment is also named for
  the dev file to be replayed.
- A fit is not resumed in the middle unless the checkpoint holds the random state; otherwise it is restarted.
- A missing fit or score in stage 1 makes the run incomplete, with no decision.

## Limits stated before the run

- One dataset, one recipe, no tuning per size: a larger set may want another learning rate or more epochs.
- `4k` still sees more different non-supports than `1k repeated`, because they come from more questions' candidate lists.
- Exp39 already gained 5.4 points on decoy questions, at 1,000 questions, by using every non-support (with 2.5 times the
  updates). A gain from more questions is a different lever, and the two may not add.
- Exp25 and exp33 leave much of the error at later picks, so the curve may be flat even if ranking after correct earlier
  passages improves.
- A gain says nothing about whether the selector uses the relation between passages.

## Priors (author's assistant, before any fit)

Stage 1 passes: 65%. `all, all negatives` is at least 10 points above `1k`: 60%.

## Budget

Kaggle T4, as in the latest experiments (AGENTS.md names Colab; the author has to accept this). **Estimated, not
measured:** stage 1 about 3 hours of fits (exp19 took 4.9 minutes per fit of 18 thousand pairs) and about 2 million
candidate scores.
Stage 2: about 1.5 hours per fit with 6 negatives and 4 hours with all negatives, so about 17 hours for MiniLM-L6, in two
or three sessions with resumed checkpoints; the larger encoder is not estimated and gets a timing run first.
