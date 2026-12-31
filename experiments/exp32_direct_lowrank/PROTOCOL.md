# Experiment 32: does a rank-16 change trained directly on the one-shot selector reach the fully trained model?

Registered by the commit of this folder, after a Codex pre-run review ([record](../reviews/exp32_prerun_codex.md)).

## Question

[Exp31](../exp31_retained_gain/README.md) showed that a rank-16 change **extracted** from the fully trained iterative
selector keeps its gain over one-shot selection. Extraction needs that full model. Can the rank-16 change be **trained
directly** on the question-only (one-shot) selector, and does it then reach the fully trained model?

## Arms

For each model and seed, from the question-only selector q (the exp19 checkpoint for hotpot_minilm6; for the four public
models, fitted again with the exp31 recipe and seed, since exp31 did not save weights):

| Arm | Trained | On |
|---|---|---|
| **direct16** | W = q + B·A, rank 16, on every matrix with both sides above 2; biases, normalization and the other matrices in full | evidence-conditioned pairs |
| direct16_question | the same | question-only pairs (the same passages and labels) |
| continued | every weight, from q | evidence-conditioned pairs |

The split into low-rank and full parameters is that of the grafts of exp21 and exp31. One epoch, the same 1,000 questions
and 18,101 pairs, the same batch order, warmup and clipping as the exp31 recipe. B starts at zero. Parameters trained in
full take the recipe rate, 2e-5.

**Learning rate of the factors.** The recipe rate is for full weights, so it is chosen per model from {1e-4, 3e-4, 1e-3}:
the rate with the most exact sets for direct16, seed 0, on the questions of [dev.json](dev.json) ([prepare.py](prepare.py):
200 of the exp21 allocation sharing no linked group, (subquestion, answer) pair or supporting passage with the fitting or
the scored questions); a tie takes the smaller. The chosen fit is the direct16 model of seed 0. direct16_question uses the
rate chosen for direct16.
A chosen rate at the edge of the grid is reported as such.

## Baselines and questions

The 718 questions of exp31 (707 two-hop, 333 linked groups). Full model, rank-16 graft and one-shot selection are the
**stored raw outcomes of exp31**, not run again. These questions have been scored: the question this experiment asks came
from their results, and nothing here is a confirmation on untouched questions. The one-shot selector fitted here is also
scored in one shot, to report how close it is to the exp31 one; this decides nothing.

## Measure, gate and tests

**exact**, as in exp31: the k greedy picks are the k supports. Per model, mean of three seeds, paired over questions,
95% bootstrap over linked groups, margin 3 points. All five models passed the exp31 gain gate.

| Test (direct16 minus) | Passes | Fails |
|---|---|---|
| **reaches full:** the full model | lower limit above −3 | upper limit below −3 |
| **reaches graft:** the rank-16 graft | lower limit above −3 | upper limit below −3 |
| **gains over one shot:** exp31's one-shot selection | lower limit above 3 | upper limit below 3 |
| **evidence needed:** direct16_question | lower limit above 0 | upper limit 0 or less |
| **rank does not limit:** continued | lower limit above −3 | upper limit below −3 |
| **iteration needed:** direct16 in one shot, own weights | lower limit above 0 | upper limit 0 or less |
| **beats question one shot:** direct16_question in one shot | lower limit above 0 | upper limit 0 or less |

Anything else is inconclusive. Across models, a claim **holds** if it passes in every model where it was run and at least
three were run (the models not run are named); otherwise "contradicted in some model", "not established" or "not testable".

**Reading, fixed now.**
- "A rank-16 change can be trained directly and reaches the fully trained model" requires *reaches full*, *evidence
  needed* **and** *beats question one shot*. The question-only arm is poor when fed passages it never trained on, so the
  comparison with its one shot is the one that shows a second epoch on question-only pairs does not do as well. A gain
  is attributed to iteration only if *iteration needed* also passes.
- If *reaches full* fails and *rank does not limit* passes, the shortfall comes from starting at q or from the training
  length, not from the rank. If both fail, the rank limit (with this optimization) costs more than 3 points, although
  rank 16 is enough to hold the change once the full model exists (exp31).
- A shortfall is a statement about this recipe and this rate grid, not about every way of training at rank 16.
- Passing is non-inferiority within 3 points, not equality. If direct16 is above the full model, that is reported, and
  no claim of superiority is made.

## Asymmetries known in advance

direct16 and continued train for a second epoch on top of q, while the full model of exp31 had one epoch from the public
model: this favors them over it. direct16 gets a rate chosen among three, while continued and the full model use the
recipe rate: this favors direct16. The cost compared is not reduced: direct16 trains as long as a full model and needs q.
This compares training recipes; it does not isolate the effect of the rank. What a pass would show is that a full
iterative model is not needed to obtain the rank-16 change.

Exact sets need only the first k picks, so iterative selection stops at k steps (exp31 ran four). The decisions are the
same; the stored ranks beyond k are not comparable.

One dataset, one recipe, four public models from one publisher, almost only two-hop questions. An exact-set gain does not
show that a relation is used (exp21). TinyBERT's margin of 3 points is large against its gain of 12.

## Budget

Kaggle quota before launch: 9.27 GPU hours until 2027-01-02. Two kernels, each running one task on each of the two T4s:
the four small models (about 3.5 h, uncertain), then ELECTRA (about 4 h, uncertain). Tasks are launched with both arms of
the headline claim first, model by model, then continued. A task is launched only if its estimate (from the exp31 logs,
times 1.25) fits before the deadline, and none outlives it: 4.5 h for the first kernel; for ELECTRA, the quota left after
the first less 20 min. An arm without all three seeds in a model is "not run" there. Nothing about the rules depends on
which arms finish. The smoke kernel decides nothing.

## Priors before scoring

Across models: reaches full 35%; reaches graft 35%; gains over one shot 85%; evidence needed 85%; rank does not limit
50%; iteration needed 75%.
