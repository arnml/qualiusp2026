# Experiment 23: does the graft keep the gain on four-hop questions?

[Protocol](PROTOCOL.md) registered at 547bfc5 before any score, after an [adversarial review](../reviews/exp23_prerun_codex.md). Run on 2026-12-28 on one Kaggle T4 (42 min), script [exp23_kaggle.py](kaggle/exp23_kaggle.py). 566 four-hop MuSiQue questions in 91 linked groups, three seeds, no training.

**This is a registered reanalysis of the exp13 questions, not a confirmation.** Their results had been read, and 321 of them share a subquestion with the questions used to fit the selectors.

## Result

**Not established, for rank 2 and for rank 16.** The full model has no demonstrated gain over one-shot selection on these questions, so there is no shown gain for a graft to keep. This does not mean that a gain is absent: the test could detect only about 12 points.

Full-support recall@5, mean of three seeds. Question-only selector (Sel-Question) in one shot: 45.3%.

| Iterative model | Recall@5 (%) | Minus one shot, 97.5% | Minus full model, 97.5% |
|---|---|---|---|
| Full (Sel-Evidence) | 49.1 | +3.8 [−4.2, 12.6], not shown | |
| Graft, rank 16 | 47.8 | +2.5 [−5.7, 11.3], not shown | −1.3 [−2.8, 0.2], **within 3 points** |
| Graft, rank 2 | 43.9 | −1.4 [−10.3, 7.7], not shown | −5.2 [−8.9, −1.1], **loses, size uncertain** |
| Question-only, iterative | 14.1 | | |

- **Rank 16 stays within 3 points of the full model.** The estimate is still negative: the descriptive 95% interval, −2.6 to −0.05, excludes zero.
- **Rank 2 loses against the full model**, with all three seeds negative (−6.5, −5.1, −3.9). Its recall is below one-shot selection, though that difference is not reliable.
- **Both grafts repair the iterative mode.** Against Sel-Question used iteratively, rank 16 gains 33.7 points [27.5, 40.3] and rank 2 gains 29.9 [23.2, 36.6] (95%). This is repair of harm, not a gain over one shot.

## Linked and not linked to the fitting questions (95%, secondary)

| Difference in points | All 566 | Linked (321) | Not linked (245) |
|---|---|---|---|
| Full − one shot | +3.8 [−3.3, 11.6] | −0.2 [−9.0, 9.0] | +9.0 [−1.7, 20.4] |
| Rank 16 − one shot | +2.5 [−4.7, 10.3] | −1.3 [−10.3, 8.0] | +7.5 [−3.0, 18.7] |
| Rank 2 − one shot | −1.4 [−9.2, 6.5] | −4.6 [−14.7, 5.7] | +2.7 [−8.2, 14.5] |
| Rank 16 − full | −1.3 [−2.6, −0.1] | −1.1 [−3.1, 0.8] | −1.5 [−3.4, 0.1] |
| Rank 2 − full | −5.2 [−8.5, −1.6] | −4.4 [−9.4, 1.1] | −6.3 [−10.1, −2.1] |

The gain is concentrated in the questions that are **not** linked to the fitting data. The sharing of subquestions therefore did not inflate it. We do not know why the linked questions gain nothing. They all come from the training file, so linkage and source cannot be separated: the dev file gives +11.4 [−3.6, 27.2] and the training file +0.6 [−7.1, 8.9].

## Other descriptive results

- **The gain shrinks as more paragraphs are kept.** Full iterative minus one shot is 4.7 points at recall@4, 3.8 at @5, 3.4 at @6, 1.2 at @7 and 0.2 at @10.
- **No single large group drives the decisions.** Leaving out each of the five largest groups in turn keeps the full gain between +2.5 and +4.8, always with zero inside the interval. Rank 2 stays reliably below the full model and rank 16 stays within 3 points.
- **Seeds:** the full gain is +5.5, +4.4 and +1.4. Exp13 had +5.5, +4.4 and +1.6 with its own models, so this run repeats that measurement and adds no independent evidence about it.

## What this says about exp13

Exp13 reported +5.5 [0.7, 10.2], p = 0.035, treating the 566 questions as independent. They form 91 groups linked by shared subquestions. Resampling the groups, its registered seed gives **+5.5 [−1.8, 13.3]** (exploratory re-reading, [power.txt](power.txt)), and the mean of three seeds is +3.8 [−3.2, 11.6]. The registered result of exp13 is not robust to this dependence. The estimate stays positive; the evidence that it is above zero does not.

## Limits

- Reanalysis of questions already read, with three updates that share data and starting model. One architecture, one dataset.
- The comparison with one shot changes both the weights and the way of selecting, and spends 74 passes a question against 20.
- The limits of 3 points are large beside a gain of 4.

**Priors.** Gain of the full model shown, 20%: it was not. Rank 16 within 3 points, 75%: it was. Rank 2 within 3 points, 15%: it was not. Rank 2 with a negative estimate against the full model, 80%: it was. Either rank keeps the gain, 15%: neither.

## Checks and deviations

- `raw.jsonl` has SHA-256 3599e672aed968cd86af89c818c9801858994e4954f1f3f63c5b3a9a566b371d, as printed by Kaggle. The registered analysis run again locally gives identical numbers ([results.json](results/results.json), [run.json](results/run.json)).
- torch 2.11.0, one Tesla T4, 12 records, about 638,000 passes.
- No deviation from the protocol after registration.
