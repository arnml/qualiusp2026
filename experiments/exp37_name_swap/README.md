# Experiment 37: does the iterative selector follow bridge names?

[Protocol](PROTOCOL.md) registered at 8b67ca4, before any GPU run, after a
[Codex pre-run review](../reviews/exp37_prerun_codex.md); an added analysis was declared at 636cf50, before any score of
the full run. Nothing was trained. One Kaggle T4, 2027-01-01: 38 minutes of run, 0.65 h of quota with the smoke.

## Result: the 5-point effect is rejected; a smaller one is there

2,220 of 2,312 questions, 613 linked groups, mean of three seeds. The original condition reproduced exp26's picks exactly
for both selectors in every seed.

Exact evidence set (%):

| Condition | Sel-Evidence iterative | Sel-Question one shot | Sel-Evidence first step |
|---|---|---|---|
| original | 60.9 | 47.9 | 44.2 |
| inject_bridge | 58.5 | 47.4 | 43.9 |
| inject_control | 60.8 | 47.9 | 44.1 |
| rename_all | 60.8 | 43.6 | 40.0 |
| break_chain | 44.9 | 44.5 | 41.0 |

**Primary:** control minus bridge is **+2.4 points [1.7, 3.1]** for the iterative selector (seeds 2.8, 1.7, 2.6). The
upper limit is below 5, under both groupings, so the registered decision is **rejected** at this size. The bridge sentence
costs 2.4 points [1.7, 3.2] against the original and the control sentence 0.1 [0.0, 0.2]. The host is picked in 6.5% of
questions with the bridge and 2.2% with the control.

**break_chain mark: undefined.** rename_all costs the one-shot selector 4.4 points [3.1, 5.6], over the 2-point limit (the
iterative selector: 0.0). By the registered table only the injection result is stated: **this sentence shows no
name-specific effect of 5 points.**

## Added analysis (not a mark)

The injection contrast at Sel-Evidence's first step is +0.3 points. The iterative contrast minus it is **+2.1 [1.3, 2.9]**
(whole-file groups [1.3, 3.0]): the bridge name misleads more once the earlier picks are in the query, as name following
predicts. The first step's picks equal exp26's question-only picks in every seed.

## Secondary, Holm over six

| | Estimate (points) | Holm p |
|---|---|---|
| injection contrast, one shot | +0.4 [0.1, 0.9] | 0.027 |
| iterative minus one shot in that contrast | +1.9 [1.1, 2.8] | < 0.001 |
| host picked, bridge minus control, iterative | +4.3 [3.3, 5.3] | < 0.001 |
| host picked, bridge minus control, one shot | +0.8 [0.3, 1.4] | 0.005 |
| break_chain: gain minus half of the original gain | −4.5 [−6.6, −2.4] | < 0.001 |
| gain over one shot, without a decoy minus with one | +16.3 [10.9, 21.9] | < 0.001 |

## Described, with no mark behind it

- Under break_chain the iterative selector loses 16.0 points [13.9, 18.2]. Its gain over its own first step goes from 16.7
  to 3.9 [0.7, 6.9], 23% kept [5, 37]; its gain over the one-shot selector goes from 12.9 to 0.4.
- Where no word of the bridge is left in the later passage (1,560 questions), that gain goes from 14.3 to 0.3 [−3.4, 3.8].
- The gain over one shot is 18.4 points without a decoy (1,476 questions) and 2.1 [−2.6, 7.0] with one (744).
- The injection contrast is 1.9 points on two hops, 3.0 on three and 0.9 [−0.4, 2.8] on four (116 questions).
- Renaming everywhere hurts the selectors that see no earlier pick (one shot −4.4, first step −4.2) and not the iterative
  one. Seen after the fact; no explanation was tested.
- The bridge survives truncation in the query in 99.6% of the steps where it should matter.

## What it does not say

- The break_chain figures do not have the registered mark: they do not show that names carry the gain.
- The primary is about one sentence at the end of one hash-chosen passage. It does not bound what a natural mention does;
  the decoy contrast, which uses natural mentions, is observational.
- A small name-specific effect is not evidence that the selector does not read the relation, nor that it does.
- The questions were scored before by these selectors: a diagnosis, not a confirmation. Other limits are in the protocol.

## Files

`results/` holds the run's output: `raw.jsonl` (picks), `allocation.json` (names and edited passages), `parity.json`,
`run.json`, `results.json`, `extra_first_step.json`. With numpy only:

    python exp37_kaggle.py --analyze results
    python exp37_extra_first_step.py results ..
