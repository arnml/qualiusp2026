# Experiment 41: if each step is told what it is looking for, does selection improve? (oracle)

**Draft, not registered.** No code, fit or score exists. The author has to approve the marks first. Revised after a
[Codex pre-run review](../reviews/exp41_prerun_codex.md) of the first draft that ended "change the design first".

## Question

MuSiQue annotates each question as a chain of subquestions. If the selector reads, at each step, the **subquestion of
that hop** (which states the relation asked for and, filled in, the bridge name), does it find more exact evidence sets
than the selector that reads only the question and its own earlier picks, above all on questions with decoys?

This measures a **ceiling with annotated text**. It is not a method: a method would have to generate the subquestion, and
that is a later experiment, drafted only if this one passes.

[Exp25](../exp25_oracle_bridge/README.md) gave the annotated bridge *answer* to selectors that had not been trained to
read it, and it did not beat their own picks. Here the selectors are trained with the extra text, and the name alone is a
separate arm.

## Arms

Exp12's recipe, as in exp19 (start at A1, MiniLM-L6, the same 1,000 questions, 6 random non-supports per question and
step). At step t the query is the question, then the extra text, then the earlier passages, newest first. **Every arm is
trained for the same 1,132 updates** (the hop-targeted arms have fewer pairs, 16,366 by the review's count against
18,101, and so go into a second pass).

| Arm | Extra text at step t | Positives at step t |
|---|---|---|
| **today** | none | every support not yet given (today's recipe) |
| **target** | none | the support of hop t only |
| **name** | the answers of the earlier hops that subquestion t refers to | the support of hop t only |
| **foil** | those answers, then the subquestion of another training question, as long as subquestion t as nearly as possible | the support of hop t only |
| **subquestion** | subquestion t, with those answers in place of `#1`, `#2` | the support of hop t only |

In the last four arms the later supports are in no pair of that step, neither positive nor negative. The four have the
same paragraphs and labels in the same order and differ only in the query. `today` is the baseline as it is used;
`target` separates the change of target from the change of input; `foil` has the extra length and the name but the wrong
relation. At hop 1 a subquestion has no reference, and `name` adds nothing. **The last answer of the chain is never
used.**

Seeds 0 to 4: 25 fits, all in one environment.

## Evaluation

The questions of exp39, unchanged: **744** with a decoy (a passage that is no evidence and contains the bridge name) and
**1,318** with none. All were scored before, so this is a screen. None shares a subquestion with the training questions.

At inference the extra text of step t is the annotated one, whatever was picked before; the earlier passages are the
selector's own picks. k = number of supports, greedy.

## Primary and decision

Exact evidence set on the 744, mean of five seeds per question. Two contrasts, both needed: **subquestion minus today**
(is it better than what we have?) and **subquestion minus target** (is it the text, and not the change of target?). 95%
intervals from 10,000 draws that resample linked groups and, separately, seeds (seed 41).

| Result | Decision |
|---|---|
| **both** estimates at least 5 points with lower limits above 0, **and** on the 1,318 the lower limit of [subquestion minus today] above −2 points | go on: draft the experiment that generates the subquestion |
| either upper limit below 5 points | stop |
| otherwise | inconclusive |

The intervals are computed with the linked groups of exp37 (247) and with groups over the whole file (171); both must
give the same decision, or it is inconclusive. 5 points is a choice: a generator will recover only part of an oracle
gain.

**Second condition on what may be said.** [subquestion minus foil], on the 744: if its lower limit is above 0, the words
of the right subquestion add beyond the name and the extra length. If not, no claim about the relation is made, whatever
the primary says.

## Reported with no mark

Every arm on both groups; share of questions with a decoy among the k picks; accuracy at each hop with the annotated
earlier passages and a fixed candidate pool; by number of hops; per seed; on the questions with no support in any
training pair, in no linked group with training (335), and without the largest whole-file group (127 of the 744).

- **Title matching:** the primary split by whether any filled subquestion contains the full title of its hop's support
  (the review counts 535 of the 744).
- **Truncation:** the share of picked-passage tokens that survive the 512-token limit, per arm.
- **Only earned text:** `subquestion` scored again giving a step its filled subquestion only if the supports it refers to
  are among the picks, and nothing otherwise. No new fit.
- **The bar of exp39:** its all-negatives arm gained 5.4 points on the 744 and 4.7 on the 1,318 (44.3 against 38.9,
  a different run). A generated method would have to be worth having beside that.

## Validity

- The `today` pairs are, one by one, those of exp12's `train.examples`.
- `target`, `name`, `foil` and `subquestion` have identical paragraph and label sequences, checked and hashed before
  fitting.
- No query of any arm contains the final answer as added text. Where an earlier answer equals the final answer, the
  question is counted and reported.
- The scoring code, on exp19's Sel-Evidence checkpoint of seed 0, gives exp38's saved picks on all but 0.5% of questions.

## Limits stated before the run

- The subquestion is written by MuSiQue's annotators. It is shorter and more direct than anything a model would produce,
  so the gain is an upper figure for this recipe, not for every way of using a decomposition.
- The subquestion's words may match the supporting passage because of how MuSiQue was built. A gain may be lexical.
- The subquestion of step t is given even if the selector picked a wrong passage before, which no real system has.
- One encoder, 1,000 training questions, one epoch.

## Priors (author's assistant, before any fit)

The primary passes: 60%. subquestion is above name: 70%.

## Budget

One Kaggle T4, as in the latest experiments (AGENTS.md names Colab; the author has to accept this). **Estimated, not
measured:** 25 fits in about 2 hours (exp39 logged about 5 minutes per comparable fit) and 3 to 5 hours of scoring; a
smoke run on fitting questions times both first. Each finished fit is written at once and reused by a re-run.
