# Experiment 38: why does a decoy beat the next evidence passage?

[Protocol](PROTOCOL.md) registered at 180a61f, before any GPU run, after
[two Codex reviews](../reviews/exp38_prerun_codex.md). Nothing was trained. One Kaggle T4, 2027-01-01: 23 minutes of run,
0.42 h of quota with the smoke. A **decoy** is a passage that is no evidence and already contains the bridge name.

## Result: supported

744 questions with a decoy, 247 linked groups (171 over the whole file), mean of three seeds. The two conditions shared
with exp37 reproduced its picks exactly, for all three selectors in every seed (18 of 18 comparisons at 0.0).

Exact evidence set (%):

| Condition | Name in supports and question / in decoys | Sel-Evidence iterative | Sel-Question one shot | Sel-Evidence first step |
|---|---|---|---|---|
| original | bridge / bridge | 38.8 | 36.7 | 34.2 |
| rename_all | control / control | 40.8 | 31.3 | 28.5 |
| rename_decoys | bridge / control | 45.2 | 39.0 | 35.8 |
| rename_supports | control / bridge | 50.0 | 29.8 | 27.6 |

**Primary:** mismatched minus matched is **+7.8 points [5.8, 10.1]** for the iterative selector (whole-file groups
[5.9, 10.3]; seeds 7.8, 7.9, 7.9). Renaming the decoys alone gives back **+6.4 [4.1, 9.0]** against the original. Both
registered conditions hold under both groupings.

**Attribution:** the same contrast at the first step is +0.3 [−0.2, 0.9], and for the one-shot selector +0.4 [−0.2, 1.1].
The iterative contrast minus the first step's is **+7.5 [5.4, 9.8]**.

In the registered words: decoys that share the chain's name cost the iterative selector more than decoys that do not, under
these renames, and part of it comes from the earlier picks.

## Secondary, Holm over four

| | Estimate (points) | Holm p |
|---|---|---|
| contrast minus the first step's | +7.5 [5.4, 9.8] | < 0.001 |
| decoy picked, matched minus mismatched, iterative | +11.3 [8.5, 14.3] | < 0.001 |
| contrast, first step | +0.3 [−0.2, 0.9] | 0.43 |
| contrast, one shot | +0.4 [−0.2, 1.1] | 0.43 |

## Described, with no mark behind it

- The iterative selector picks a decoy in 37.4% of questions as written, 38.3% under rename_all, 27.0% under
  rename_decoys and 26.1% under rename_supports.
- The contrast is 8.5 points on two hops, 7.1 on three and 8.3 [0.8, 24.3] on four (36 questions); 8.1 where no word of
  the bridge is left after renaming (472); 7.9 where no decoy shares a support's title (525).
- **Training questions, gold against decoy at the step that needs the bridge.** The next support outscores a decoy drawn as
  a negative at that step in 84.7% of cases and one never drawn for the question in 84.1% (one shot: 92.6 and 89.3); other
  non-supports, about 97%. The two sides are different sets of questions (200 and 179, 92 in both), so **this says nothing
  about whether drawing more negatives would help**.
- On new questions' decoys the figure is 78.4% (one shot 82.6).
- Free-running exact sets on training questions with a decoy: iterative 48.3, one shot 56.8; on new ones 38.6 and 36.5.
  Without a decoy: 79.8 and 71.8 in training, 72.2 and 53.8 on new ones.

## What it does not say

- Renaming changes more than a shared name (titles, token counts, coherence), and there was no placebo rename of another
  name in the same decoys.
- It does not show that the selector ignores the relation between passages, only that sharing the name matters.
- The name is not the whole story: with the names mismatched a decoy is still picked in about a quarter of the questions.
- All questions had been scored before, and exp37's decoy picks had been read: a diagnosis, not a confirmation.
- One checkpoint family, one epoch on 1,000 questions, three seeds held fixed, one dataset.
- No selector was trained to resist this. Whether a training change removes the effect without losing the iterative gain is
  open.

## Files and reproduction

`results/` holds `design.json`, `raw.jsonl`, `parity.json`, `run.json` and `results.json`.

```
python exp38_kaggle.py --analyze results   # numpy only: recomputes results.json (identical to the Kaggle one)
python -B test_code.py                     # code checks on invented questions
kaggle kernels push -p .                   # the registered run
```
