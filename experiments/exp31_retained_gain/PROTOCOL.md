# Experiment 31: how much of the gain over one-shot selection does a low-rank graft keep?

Registered by the commit of this folder, after a [Codex pre-run review](../reviews/exp31_prerun_codex.md) and a second
opinion from a Claude Opus subagent ([summary](../reviews/exp31_second_opinion.md)), both on an earlier draft.

## Question

Earlier recovery figures compare a graft with the question-only selector **given passages it never saw in training**.
What one would deploy instead of iterating is that selector **in one shot**. Against this baseline, on the exact
evidence set, does the iteratively trained selector gain anything, how much of the gain do grafts of rank 2 and 16 keep,
and does the answer hold for other starting models?

Where the question came from: rereading the raw outcomes of exp21 (870 questions) on the exact set, rank 2 kept about
two thirds of the full model's gain over one-shot selection (+9.5 of +14.4 points) and rank 16 nearly all of it
(+14.2). Recall@5 had hidden this. That reading is after the fact; this experiment tests it on other questions.

## Questions scored

The 718 MuSiQue training questions of [allocation.json](allocation.json) (707 two-hop, 8 three-hop, 3 four-hop; 333
linked groups, links followed through the whole training file, at most 10 per group), chosen by [prepare.py](prepare.py)
from metadata: not named by the files of exp18 to exp21, exp23, exp25 to exp27 or exp29, and sharing no subquestion,
(subquestion, answer) pair or supporting passage with the fitting questions or with the questions of exp19 and exp21.

**Not untouched.** Exp14 scored many of these questions with refits of the same selector recipe and reported recall@5
of iterative and one-shot selection for them; no experiment looked at grafts or at the exact set on them. Excluding
them too would leave too few questions. No selector scored here was fitted on any of them.

## Selectors

- **hotpot_minilm6:** the Sel-Question and Sel-Evidence checkpoints of exp19, checked by hash, not refitted. This is the
  confirmation on other questions.
- **minilm6, minilm12, tinybert, electra:** public MS MARCO cross-encoders at pinned revisions, each fitted as a
  question-only and an evidence-conditioned selector on the same 1,000 questions and 18,101 pairs as exp19, with the
  exp12 recipe and truncation chosen pair by pair. This is the generalization.

Seeds 0 to 2. Grafts on the question-only selector as in exp21: rank 2, rank 16, and rank 2 plus random directions with
the singular values of components 3 to 16.

## Measure

**exact**: the k greedy picks of a selector, each appended to the query, are the k supports (k given). One-shot: the k
best passages of the question-only selector with no earlier passage. Recall@5 is reported only for comparison with
earlier experiments. Every variant is also run in one shot with its own weights: a graft's gain over the question-only
selector can come from better ranking with no earlier passage, which the last test and the reported contrasts show.

## Gate and tests (per model, mean of three seeds, 95% bootstrap over linked groups, margin 3 points)

**Gain (gate):** evidence-conditioned minus one-shot. Passes if the lower limit is above 3 points; fails if the upper
limit is below 3.

| Test (on exact) | Passes | Fails |
|---|---|---|
| **rank 16 keeps:** rank 16 − full | lower limit above −3 | upper limit below −3 |
| **rank 16 adds:** rank 16 − rank 2, and rank 16 − rank 2 plus random | both lower limits above 0 | either upper limit 0 or less |
| **rank 2 loses:** rank 2 − full | upper limit below −3 | lower limit above −3 |
| **rank 2 still gains:** rank 2 − one-shot | lower limit above 0 | upper limit 0 or less |
| **iteration is needed:** evidence-conditioned, iterative − its own one shot | lower limit above 0 | upper limit 0 or less |

Anything else is inconclusive.

**A claim "holds across models"** if it passes in every gated model and at least three of the five are gated. Otherwise
"contradicted in some model", "not established" or "not testable". The claims are reported separately, with every model
shown. Requiring every gated model needs no correction for the number of
models; the statement is about the gated models, chosen by the same outcomes, and is read as such.

**Reading, fixed now.** If rank 16 keeps and adds: the gain that iteration has over one-shot selection is carried
by a low-rank change (rank 16). If *iteration is needed* fails, the gain over question-only one-shot is better ranking,
not iteration, and is worded so. If rank 2 also loses: the rank-2 result of exp12 and exp16 is about repair, and rank 2
is not enough for the gain. If rank 2 does not lose (the test fails), rank 2 is enough and the reading from exp21 was
wrong. In a model that does not pass the gate, iteration has no useful gain to keep and nothing is claimed for it.

## What this is, and limits known in advance

A measurement study, not a new method. That iteration helps exact match is known (Beam Retrieval and earlier work);
low-rank extraction of a fine-tuning change is known. What would be ours is how much of the gain over a natural baseline
a graft keeps, under matched controls, on several small models. The questions are almost all two-hop, so nothing is
claimed about longer chains. One dataset; four public models from one publisher; one recipe. An exact-set gain does not
show that a relation is used (exp21: names explain much of the benefit). The number of picks is given.

## Deviations from the reviews

Not followed from the second Codex round: no 99.5% simultaneous intervals for the across-model verdict (the conditional
wording above instead). Its other points are in the code or the text.

## Budget and priors

Two Kaggle T4 kernels (four models; ELECTRA), about 7 GPU hours together, uncertain. Raw outcomes are saved per model
and seed. The smoke runs check the code on a few questions and decide nothing.

Priors before scoring: gain passes in hotpot_minilm6 80%, in at least three models 65%; rank 16 keeps, across models,
55%; rank 16 adds 50%; iteration is needed 65%; rank 2 loses 40%; rank 2 still gains 50%.
