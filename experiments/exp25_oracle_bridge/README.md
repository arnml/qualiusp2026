# Experiment 25: how much can an ideal bridge add? (stage 1 of the pilot)

[Protocol](PROTOCOL.md) registered at 1db0151, before scoring, after a
[Codex pre-run review](../reviews/exp25_prerun_codex.md). Nothing was trained. One Kaggle T4, 2026-12-29: scoring
took 67 minutes.

## Result: go on

Exact evidence set on 1,156 MuSiQue training questions (1,040 of 3 hops, 116 of 4) in 186 linked groups, mean of
three seeds.

| Condition | All | 3 hops | 4 hops |
|---|---|---|---|
| q_only (question alone, one pass) | 38.6 | 39.8 | 27.6 |
| q_bridge | 45.2 | 45.7 | 40.5 |
| e_bridge (annotated bridge answers) | 47.5 | 47.4 | 48.9 |
| e_iter (its own earlier picks) | 50.3 | 50.8 | 45.7 |
| e_gold (gold earlier passages) | 65.3 | 65.1 | 67.2 |

| Contrast (points, 95% interval) | All | 3 hops | 4 hops |
|---|---|---|---|
| **e_bridge − q_only (primary)** | **+8.9 [4.8, 13.1]** | +7.6 [3.3, 11.8] | +21.3 [5.8, 32.9] |
| q_bridge − q_only | +6.6 [2.9, 10.3] | +5.9 [1.9, 9.7] | +12.9 [−0.4, 24.8] |
| e_iter − q_only | +11.7 [6.6, 16.6] | +11.0 [5.8, 16.0] | +18.1 [0.7, 30.5] |
| e_gold − q_only | +26.7 [21.2, 32.1] | +25.2 [19.6, 30.9] | +39.7 [21.9, 51.9] |
| e_bridge − e_iter | −2.7 [−6.9, 1.5] | −3.4 [−7.6, 1.0] | +3.2 [−8.3, 16.5] |

The registered rule asks for a gain of at least 3 points with the interval above 0. The gain is 8.9 and the lower
limit 4.8, so the decision is **go on to stage 2**. The primary is +9.6, +8.6 and +8.7 in seeds 0, 1 and 2.

## Secondary (no decision)

- **The oracle does not beat ordinary iteration.** With no annotation, the selector's own earlier picks gain 11.7
  points over q_only, and e_bridge is 2.7 points below e_iter (interval includes 0). A bare bridge answer, given to
  these selectors, adds no demonstrated value over the passages they already feed back.
- Top-1 at hops that refer to an earlier one, earlier supports removed: q_only 51.3, q_bridge 54.9, e_only 47.8,
  e_bridge 58.1, e_gold 62.0. No intervals.
- Noise for the pilot: on these groups the smallest effect detectable with 80% power is about 6.7 points if the
  arms differ as much as e_bridge and q_only (ICC 0.15), and 8.2 as much as e_iter and q_only (ICC 0.17). Both are
  above the 3-point margin. The figure assumes fixed checkpoints and leaves out the variance of new fits.

## Limits

- The primary changes the checkpoint and the selection procedure together with the answer. Exact set for Sel-Evidence
  without the answer (e_only, one pass) was not scored, so the 8.9 points cannot all be credited to the answer. At
  the hop level the same checkpoint goes from 47.8 to 58.1 when the answer is added.
  [Exp26](../exp26_answer_control/README.md) later scored e_only: 34.2, so the answers add 13.4 points.
- A gate, not a confirmation: some questions had been scored in exp14, exp20 and exp21.
- The selectors never saw a bare answer after the question in training.
- Groups link only the selected questions. The pre-run review says grouping over the whole training file gives fewer,
  larger groups; that analysis was not run.

## Files and checks

`results/` holds `allocation.json`, `raw.jsonl`, `results.json` and `run.json`. The script hash in `run.json` is that
of the registered script, the hash of `raw.jsonl` matches, and `analyze()` run again on the downloaded rows gives
`results.json` exactly. No deviation from the protocol.
