# Compute times

Measured wall-clock times, with their source. **Rounded values marked "about" come from reports. Missing times are marked, not estimated.** CPU runs used a personal computer without a GPU and may include other load. GPU runs used one Tesla T4.

A *pass* is one question–paragraph pair scored by the 22.7M-parameter selector. Passes do not depend on the machine, so they are the cost measure used in the text.

## Training

| Exp | Model | Pairs | Steps | Hardware | Time | Source |
|---|---|---|---|---|---|---|
| 02 | Sel-HotpotQA | about 90k questions | 28,115 | T4 | about 50 min | [report](exp02_cross_encoder/README.md) |
| 09 | Sel-Question-8k | | | CPU | 43.2 min | [log](exp09_iterative_rerank/results/train_info_m1.json) |
| 09 | Sel-Evidence | 18,101 | 1,132 | CPU | **310.5 min** | [log](exp09_iterative_rerank/results/train_info_m1_iter.json) |
| 16 | 2Wiki: iterative / control, seeds 0 and 1 | 19,028 | 1,190 | T4 | 4.8 / 3.2, 3.3 min | [`train_info`](exp16_rank2_replication/results/hits_compact.json) |
| 16 | HotpotQA: iterative / control, seeds 0 and 1 | 14,966 | 936 | T4 | 3.3 / 2.4, 2.4 min | same |
| 19 | Sel-Evidence, seed 2 | 18,101 | 1,132 | T4 | **4.9 min** | `train_info.json` beside the model on Drive |
| 19 | Sel-Question, seed 2 | 18,101 | 1,132 | T4 | 2.9 min | same |

The same recipe took 310.5 min on the CPU and 4.9 min on a T4, about 63 times less. Iterative training takes longer than its control because the earlier passages make the inputs longer.

## Scoring

| Exp | Work | Hardware | Time | Source |
|---|---|---|---|---|
| 05 | Selector scores for 4,000 questions | CPU | about 1.5 h | [report](exp05_failure_anatomy/README.md) |
| 06 | 44 graft configurations | CPU | 4.9 h, summed | [dev300](exp06_skill_size/results/grafts_dev300.jsonl), [dev1000](exp06_skill_size/results/grafts_dev1000.jsonl) |
| 08 | One-shot scores for 5,400 questions | CPU | about 63 min | [report](exp08_musique/README.md) |
| 11 | 34 graft configurations | CPU | 9.5 h, summed | [dev300](exp11_iteration_skill/results/grafts_dev300.jsonl), [test](exp11_iteration_skill/results/grafts_test.jsonl) |
| 21 | 45 variants on 870 questions, 3.6 million passes | T4 (Kaggle) | **3 h 22 min** | Kaggle log; 12,091 s to the end of the analysis |
| 23 | 4 models × 3 seeds on 566 four-hop questions, 638,000 passes | T4 (Kaggle) | **42 min** | [run.json](exp23_graft_four_hop/results/run.json), 2026-12-28 20:34 to 21:16 UTC |
| 19 | Nine trainings and all scoring | T4 (Colab) | about 2 h | [report](exp19_evidence_controls/README.md) |
| 20 | 15 trainings and all scoring | two T4s (Kaggle) | 2 h 30 min | [run.json](exp20_role_contrast/results/run.json) |

**Not recorded:** session times of experiments 12 to 14, 17 and 18, and scoring time of 16. Their protocols give estimates only. Experiments 3, 4, 7, 10 and 15 are not tabulated here. Times of exp04 are in [its report](exp04_astra_edit/README.md).

## Why experiment 21 takes hours

It trains nothing, but it scores a lot. A question with a chain of *L* supports needs 3 × (21 − *L*) passes for the three conditions (correct passages, no prefix, names only), and 74 more for iterative selection.

| Part | Passes |
|---|---:|
| Three conditions, 45 variants | 2,213,460 |
| Iterative selection, 21 variants | 1,351,980 |
| One-shot selection, 3 models | 52,200 |
| **Total** | **3,617,640** |

This is about 300 passes per second. A variant with iterative selection took about 7 min and one without it about 2.2 min.

- The 45 variants are 15 per seed: two original models, seven ranks, five random controls and one graft without the top two components. The random controls alone take 737,820 passes. The pre-run review asked for several draws.
- Inputs hold up to 512 tokens, because the earlier passages come before each candidate.
- The registered code scores one variant at a time on one GPU, in 32-bit precision. **Seeds could have run in parallel on the two T4s that Kaggle offers.** This would change the time, not the results. We did not change the registered code during the run.

## From now on

Experiments registered after this date must save start, end, hardware and number of passes with their results.
