# Experiment 32: a rank-16 change trained directly on the one-shot selector

**Not established across the five models.** Training a rank-16 change directly on the one-shot selector reaches the
fully trained iterative model (within 3 points of exact sets) in the four smaller models. In ELECTRA it is 4.3 points
below and the test is inconclusive. Rules in [PROTOCOL.md](PROTOCOL.md), registered at 8789abe after a
[pre-run review](../reviews/exp32_prerun_codex.md). All 75 tasks ran; no arm or seed is missing.

Exact sets (%), mean of three seeds, 718 questions. *Full*, *graft* and *one shot* are the stored outcomes of exp31.

| Model | One shot | Full | Rank-16 graft | **Direct rank 16** | Direct, question-only pairs | Continued, all weights |
|---|---|---|---|---|---|---|
| hotpot_minilm6 | 55.1 | 66.9 | 65.7 | **68.4** | 31.1 | 66.0 |
| minilm6 | 38.5 | 64.5 | 64.2 | **66.7** | 43.6 | 64.1 |
| minilm12 | 40.9 | 61.7 | 60.9 | **66.6** | 37.6 | 62.4 |
| tinybert | 14.3 | 26.7 | 26.6 | **34.2** | 17.3 | 27.1 |
| electra | 41.0 | 60.7 | 59.1 | **56.5** | 26.1 | 57.8 |

Direct rank 16 minus each comparator, in points (95% bootstrap over linked groups):

| Model | Full (reaches full) | Continued (rank does not limit) |
|---|---|---|
| hotpot_minilm6 | +1.5 [−0.7, 3.8] passes | +2.4 [0.6, 4.2] passes |
| minilm6 | +2.2 [−0.4, 4.9] passes | +2.6 [0.6, 4.6] passes |
| minilm12 | +4.9 [2.7, 7.1] passes | +4.1 [2.2, 6.1] passes |
| tinybert | +7.4 [4.6, 10.3] passes | +7.1 [4.6, 9.6] passes |
| electra | −4.3 [−6.3, −2.3] **inconclusive** | −1.4 [−2.6, −0.1] passes |

| Registered claim | Verdict |
|---|---|
| reaches full | **not established** (ELECTRA inconclusive) |
| reaches graft | **not established** (ELECTRA −2.6 [−4.6, −0.7], inconclusive) |
| gains over one shot | holds across models |
| evidence needed | holds across models |
| rank does not limit | holds across models |
| iteration needed | holds across models |
| beats question one shot | holds across models |

The headline reading needs *reaches full*, so it is **not** met: we do not claim that a rank-16 change trained directly
reaches the fully trained model in general.

## Reading with care

- **The four leads over the full and continued models are not a result of superiority.** The protocol rules that claim
  out, and the comparison was not even: direct16 had its learning rate chosen among three, the others did not.
  [Exp35](../exp35_fair_tuning/PROTOCOL.md) is registered to test this on held-out questions; it has not run.
- The chosen factor rate is 1e-3, the **top edge of the grid**, in hotpot_minilm6, minilm6 and minilm12, and 3e-4 in
  tinybert and electra.
- In ELECTRA the continued model is also below the full model (57.8 against 60.7, not a registered difference). This
  run does not say why ELECTRA differs.
- The 718 questions had been scored before, 707 have two hops, and this is one dataset and one recipe. The five
  models come from one publisher.
- direct16 and continued train for a second epoch on top of the one-shot selector, and direct16 needs that selector
  and as many steps as a full model. Nothing here shows a saving.
- A rank-16 change trained directly is LoRA with full biases and normalization. It is not a new method.

## Checks

- The refitted one-shot selectors rank identically to exp31 in the four small-model checks. In ELECTRA 97.9% of ranks
  agree (40.9% against 41.0% exact).
- SHA-256 of all 60 raw files matches `run_small.json` and `run_electra.json`.
- Kaggle T4, two kernels, about 6.6 GPU hours including the smoke test.

Run: `uv run python test_code.py`, then `uv run python analyze.py results/raw_*.jsonl`. Output in
[results/](results/). The ELECTRA kernel log came back empty from Kaggle, so only the small-model log is kept.
