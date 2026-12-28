# Experiment 23: does the graft keep the gain on four-hop questions? (registered before scoring)

## Why

Exp13 found that the evidence-conditioned selector, used iteratively, beats the question-only control in one shot on four-hop questions (recall@5 0.500 against 0.445). Exp21 found that grafts of rank 2 and 16 keep much of the full model's behaviour on two and three hops. No graft has been tested on four hops.

**This is a registered reanalysis, not a confirmation.** The 566 questions are those of exp13. Their results were read before these rules were written, the recipe that fitted these models is the one evaluated on them, and 321 questions share a subquestion with the fitting questions. The decisions below describe these questions and do not generalize to new ones. No reserved question is used.

## What exp13 looks like when re-read (before registration, [power.py](power.py), [power.txt](power.txt))

Exp13 treated its questions as independent. They are not.

- The 566 questions form 91 groups linked by shared subquestions (largest 23).
- **321 of them share a subquestion with the 1,000 questions used to fit the selectors.** All 321 come from the training file. The 166 dev questions and 79 training questions share none.
- Resampling the groups, the exp13 gain is +5.5 points [−1.8, 13.3] with seed 0, not the [0.7, 10.2] reported. The mean of three seeds is +3.8 [−3.2, 11.6].
- The gain is +9.1 on the 245 questions not linked and −0.2 on the 321 linked (means of three seeds).

These numbers use the exp12 models. They shaped the secondary analyses and the power statement below. The primary set stays the 566, as planned.

## Models

The three pairs of exp19 (Sel-Question and Sel-Evidence, seeds 0 to 2), checked by hash. Grafts of ranks 2 and 16 are built by the exp21 code from Sel-Question, unchanged: the biases, normalization and the two matrices with a side of 1 or 2 take the full change. Nothing is trained.

Each model ranks the 20 paragraphs of each question iteratively (four greedy steps) and in one shot, with the exp19 code.

## Measure

Full-support recall@5 (all four supports in the top five), as in exp13. The comparator is Sel-Question in one shot. Intervals are percentile bootstrap over the 91 linked groups, 10,000 draws, seed 23, after averaging the three seeds.

## Registered tests

Every interval here is at 97.5%, because there is one decision for each of two ranks.

**Gain over one shot**, for Sel-Evidence, rank 16 and rank 2: the model used iteratively minus Sel-Question in one shot.

| Interval | Label |
|---|---|
| Above 0 and all three seeds positive | shown |
| Not shown, upper limit below 3 points | at most 3 points |
| Anything else | not shown |

**Against the full model**, for rank 16 and rank 2: the graft minus Sel-Evidence, both iterative.

| Interval | Label |
|---|---|
| Lower limit above −3 points | within 3 points |
| Upper limit below −3 points | loses more than 3 points |
| Upper limit below 0 | loses, size uncertain |
| Anything else | inconclusive |

**Answer for each rank, on its own.** The graft *keeps the gain, within a 3-point tolerance* only if the gain of Sel-Evidence is shown, the gain of the graft is shown and the graft is within 3 points of Sel-Evidence. Otherwise it is *not established*, and we say which part failed. This does not mean that the gain is lost. A 3-point tolerance is large beside a gain of a few points, so the absolute gains and losses are reported next to the label.

The gain over one shot changes the weights and the way of selecting. It measures the use of the system. It does not isolate the graft. For that we report each graft minus Sel-Question **iterative** (secondary).

## Secondary and descriptive (95%, no decision)

- The five contrasts above, and each graft minus Sel-Question iterative, on all questions, on those linked and not linked to the fitting questions, and on the dev and training files. The linked and not linked results are reported next to the overall ones.
- The five primary contrasts again, leaving out each of the five largest linked groups in turn.
- Recall@4 to @10 of every model, iterative and in one shot.
- Share of the full gain that each graft keeps, only if the lower limit of the full gain is above 0.
- Results by seed.

## Precision

From [power.txt](power.txt).

- **Gain over one shot: badly underpowered.** With linked groups resampled, the standard error is about 3.8 points. At 80% power and 97.5% confidence this detects about 12 points. For a gain of 4 points the power is about 12%. We expect the three gains to read *not shown*, and then neither rank can be said to keep the gain.
- **Against the full model the power is unknown and only bounded by scenarios.** The spread on four hops and the effect of the groups on this contrast are not known. If the two models are truly equal, the chance of reading *within 3 points* ranges over the scenarios from 7% to 93% for rank 2 and from 27% to 100% for rank 16. An inconclusive result is not evidence of a loss.

## Priors

Gain of Sel-Evidence shown: 20%. Rank 16 within 3 points: 75%. Rank 2 within 3 points: 15%. Rank 2 with a negative estimate against the full model: 80%. Either rank keeps the gain: 15%.

## Budget and records

One Kaggle T4, under two hours, no training, no paid API. About 638,000 passes. Results are read only when all 12 records exist. Each record stores its start, end and passes; the run stores hardware, versions and hashes. A failed session is resumed or repeated from the same commit, and no record is replaced because of its value.

## Limits

One architecture and one dataset. Models fitted on two, three and four-hop questions of which 1,000 share subquestions with more than half of the evaluation set. Three updates that share the data and the starting model. The one-shot comparator spends 20 passes a question and iterative selection 74.

## Review before running

The [adversarial review](../reviews/exp23_prerun_codex.md) (Codex, `gpt-6-sol`; the configured `gpt-6.2-sol` was refused for this account) raised four blocking problems. All were addressed: the study is declared a reanalysis; the contrast against Sel-Question iterative was added; the two ranks are judged separately instead of in a sequence; the analysis now refuses incomplete, mixed or malformed records, and the run requires the pinned commit and a GPU. We also added the leave-one-group-out table, the power scenarios, the tolerance wording and three tests of failure cases.
