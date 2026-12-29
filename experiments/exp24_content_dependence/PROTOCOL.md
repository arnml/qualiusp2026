# Experiment 24 (pilot): can training make the benefit of an earlier passage depend on its content?

**DRAFT, NOT PURSUED (author's decision, 2026-12-28; kept as future work). Not registered, nothing fitted or scored. Do not run as written:** the [adversarial review](../reviews/exp24_prerun_codex.md) found that arm D can pass the gate while ignoring the earlier passage, and that the primary measure can rise because D gets worse without one.

## Why

Training a selector with the earlier passages in the input repairs the harm those passages cause, and adds a smaller benefit. Training with another question's passages already recovers about half of the recall gap ([exp19](../exp19_evidence_controls/README.md)). In exp19 and [exp21](../exp21_benefit_by_rank/README.md), much of the benefit is explained by names. Nothing in this training requires the model to check that the passage belongs to the question.

Constructed counterexamples are not a safe fix. In [exp20](../exp20_role_contrast/README.md) they taught an adjacency rule and lowered natural accuracy. In exp22 (results not yet written up), the arm whose training broke that rule solved almost no constructed case, not even active sentences. A null is therefore uninterpretable unless we show that each arm learned its own training examples.

## Question

Do counterexamples built from natural passages (the same question and candidates after a wrong earlier passage) increase the benefit of the correct earlier passage?

## Arms

All start from Sel-HotpotQA and use the exp12 recipe, 1,000 MuSiQue training questions, seeds 0 to 2.

| Arm | Training input |
|---|---|
| A question-only | question |
| B mismatched | question + another question's earlier passages (`donors.json` of exp19) |
| C evidence | question + the correct earlier passages |
| D counterexample | C, plus each later step again with the donor's passages. The earlier gold passages are positives, the later gold passage is **negative**, other passages negative |
| E relabelled | exactly the texts of D, with the later gold passage **positive** |

D and E differ only in the labels of the added later-gold pairs. A to C repeat exp19 (its models are not available on Kaggle).

## Gate: did each arm learn its training examples?

On its own training pairs, D must rank the later gold passage below the earlier gold passages after a wrong prefix, and above the other passages after the right prefix, in at least 80% of training steps. Below that, the result is "not learned" and no test on natural questions is interpreted.

## Evaluation

The 526 MuSiQue questions of exp19. They were scored before, so **the pilot is exploratory** and supports no claim in the text.

| | Measure (final support) | Comparison |
|---|---|---|
| Primary | benefit: correct earlier passages minus no earlier passage, same model | D minus E |
| Secondary | correct minus mismatched | D minus E, D minus C |
| Secondary | bridge names only minus no passage | by arm |
| Guard | iterative recall@5 | D must not fall more than 3 points below C |

Intervals: bootstrap over groups of questions linked by shared subquestions (exp23), seeds averaged.

**Going on to a confirmation:** D minus E on the primary measure is at least 5 points and positive in all three seeds, and the guard holds. The confirmation would need its own registration on questions never scored; how many remain has to be counted first.

## Known weaknesses

- **A gate can satisfy the counterexamples.** A model may notice that the prefix does not match the question and lower passages that do not resemble the question, without linking prefix and candidate. D minus E cannot exclude this.
- Names, not relations: a gain can come from matching the bridge name.
- Power: in exp19 the interval of a difference of this kind had a half-width of about 5 points. Effects under about 7 points will likely stay open.
- One architecture, one dataset, one dose of counterexamples.

## Budget

15 fits of about six minutes on a T4, plus scoring: about three T4 hours (estimate from exp19, exp21 and exp22).

## Afterwards: a count of natural reversals

[count_reversals.py](count_reversals.py) ([output](reversal_counts.txt)), no model. With the full question, the 1,000 fitted training questions and the 526 exp19 questions hold no reversal. With the subquestion as the query they hold 103 and 65 disjoint pairs, mostly with the bridge name in both paragraphs. This is a count by string match; only a sample of pairs was read.
