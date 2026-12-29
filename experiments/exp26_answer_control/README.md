# Experiment 26: the control exp25 lacks

[Protocol](PROTOCOL.md) registered at 2be0938, before scoring, after a
[Codex pre-run review](../reviews/exp26_prerun_codex.md). Nothing was trained. One Kaggle T4, 2026-12-29: 40 minutes.

## Result: the gate holds

Exact evidence set on the 1,156 questions and 186 linked groups of [exp25](../exp25_oracle_bridge/README.md), mean of
three seeds.

| Condition | All | 3 hops | 4 hops |
|---|---|---|---|
| **e_only** (Sel-Evidence, question alone) | 34.2 | 35.4 | 23.3 |
| q_only (Sel-Question, question alone) | 38.6 | 39.8 | 27.6 |
| e_bridge (annotated bridge answers) | 47.5 | 47.4 | 48.9 |
| e_iter (its own earlier picks) | 50.3 | 50.8 | 45.7 |

| Contrast (points, 95% interval) | All | 3 hops | 4 hops |
|---|---|---|---|
| **e_bridge − e_only (primary)** | **+13.4 [9.4, 17.4]** | +12.0 [8.1, 16.0] | +25.6 [11.6, 37.1] |
| e_iter − e_only | +16.1 [11.2, 21.0] | +15.4 [10.3, 20.5] | +22.4 [6.9, 33.3] |
| e_bridge − e_iter | −2.7 [−6.9, 1.5] | −3.4 [−7.6, 1.0] | +3.2 [−8.3, 16.5] |
| e_only − q_only | −4.4 [−6.2, −2.8] | −4.4 [−6.3, −2.7] | −4.3 [−8.7, −1.2] |

The primary is +13.6, +13.9 and +12.5 in seeds 0, 1 and 2. With the registered rule, **the oracle answer text
improves exact-set retrieval** and exp25's gate to stage 2 holds.

## What it says about exp25

- Exp25's 8.9 points were the sum of two opposite parts: the answers on Sel-Evidence (+13.4) and the change of
  checkpoint (−4.4). The gate understated what the answers add.
- On the same checkpoint, the model's own earlier picks add 16.1 points and the annotated answers 13.4. The oracle
  answer is still not shown to beat iteration.

## Limits

- A control for a gate, not a confirmation. Related numbers of exp25 were seen before the rule was written, and a pass
  was expected.
- The answer can help through name or topic matching; no wrong-answer arm was run, and no relation claim follows.
- The selectors never saw a bare answer after the question in training.

## Files and checks

`results/` holds `raw.jsonl` (outcomes and picks), `results.json` and `run.json`.

- The script hash in `run.json` is that of the registered script, and the hash of `raw.jsonl` matches.
- Scored again with exp25's encoding, q_only, e_bridge and the per-hop top-1 without the answer agree with exp25 on
  every question and seed.
- Pair-by-pair truncation changed no outcome of q_only or e_bridge. Greedy steps and one pass gave e_only the same
  outcomes on every question.
- With groups linked over the whole training file (118 groups), the primary interval is [10.0, 16.8].
- `analyze()` run again locally on the downloaded rows reproduces `results.json`, except the whole-file grouping,
  which needs the MuSiQue file and was not recomputed. No deviation from the protocol.
