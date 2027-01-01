# Statistical re-check of saved results (2027-01-01)

**Every analysis here is exploratory**: chosen after the results were known. No GPU, no new model run. Input: repository at 746cac6, read only.

Run from any folder: `python3 -I -B claims.py REPO`, then `power.py`, `checks.py`, `times.py` with the same argument. Each writes a `.json` beside it.

## 1. Headline differences

Points of exact set, mean of 3 seeds. CI: 95% bootstrap over linked groups, seeds fixed. p: sign flip of whole groups (100,000 draws, floor 0.00001). Holm over these 29 rows. Two-level: seeds and groups resampled (understates seed variance with 3 seeds). Seed-aware: full seed variance and a t quantile.

| Difference | Points | CI | p | Holm p | Per seed | Two-level | Seed-aware |
|---|---|---|---|---|---|---|---|
| exp31 iterative full - one-shot, hotpot_minilm6 | +11.8 | [7.2, 16.5] | 0.00001 | 0.0003 | +13.7, +11.7, +10.0 | [6.8, 16.9] | [6.6, 17.0] |
| exp31 iterative full - one-shot, minilm6 | +26.0 | [20.3, 32.0] | 0.00001 | 0.0003 | +25.5, +26.2, +26.3 | [20.2, 32.0] | [20.1, 31.9] |
| exp31 iterative full - one-shot, minilm12 | +20.8 | [16.0, 26.0] | 0.00001 | 0.0003 | +16.9, +23.0, +22.7 | [14.9, 26.9] | [13.9, 27.8] |
| exp31 iterative full - one-shot, tinybert | +12.4 | [7.7, 17.3] | 0.00001 | 0.0003 | +12.0, +12.5, +12.8 | [7.6, 17.4] | [7.6, 17.3] |
| exp31 iterative full - one-shot, electra | +19.7 | [15.1, 24.4] | 0.00001 | 0.0003 | +21.3, +20.6, +17.1 | [14.5, 25.0] | [14.2, 25.2] |
| exp26 own earlier picks (e_iter) - one-shot (q_only) | +11.7 | [6.6, 16.6] | 0.00001 | 0.0003 | +12.0, +11.4, +11.6 | [6.5, 16.7] | [6.6, 16.7] |
| exp31 rank-16 graft - full, hotpot_minilm6 | -1.2 | [-1.9, -0.5] | 0.00194 | 0.0213 | -1.1, -1.5, -0.8 | [-2.1, -0.3] | [-2.0, -0.3] |
| exp31 rank-16 graft - full, minilm6 | -0.3 | [-0.8, 0.3] | 0.42166 | 0.7669 | +0.0, -0.4, -0.4 | [-1.0, 0.5] | [-0.9, 0.4] |
| exp31 rank-16 graft - full, minilm12 | -0.8 | [-1.5, -0.2] | 0.02473 | 0.1978 | -0.4, -0.8, -1.1 | [-1.7, 0.0] | [-1.6, 0.0] |
| exp31 rank-16 graft - full, tinybert | -0.2 | [-0.5, 0.1] | 0.34474 | 0.7669 | -0.1, -0.1, -0.3 | [-0.6, 0.1] | [-0.5, 0.1] |
| exp31 rank-16 graft - full, electra | -1.6 | [-2.4, -0.9] | 0.00002 | 0.0003 | -2.2, -1.1, -1.5 | [-2.8, -0.5] | [-2.7, -0.5] |
| exp32 direct16 - full, hotpot_minilm6 | +1.5 | [-0.6, 3.8] | 0.19172 | 0.7669 | +0.4, +1.8, +2.4 | [-1.0, 4.2] | [-1.0, 4.1] |
| exp32 direct16 - full, minilm6 | +2.2 | [-0.4, 4.9] | 0.10873 | 0.6524 | +2.9, +1.2, +2.5 | [-0.7, 5.2] | [-0.6, 5.1] |
| exp32 direct16 - full, minilm12 | +4.9 | [2.7, 7.1] | 0.00001 | 0.0003 | +8.1, +3.2, +3.3 | [1.4, 8.5] | [-0.4, 10.1] |
| exp32 direct16 - full, tinybert | +7.4 | [4.6, 10.3] | 0.00001 | 0.0003 | +7.5, +7.1, +7.7 | [4.5, 10.6] | [4.5, 10.4] |
| exp32 direct16 - full, electra | -4.3 | [-6.4, -2.3] | 0.00004 | 0.0006 | -3.1, -5.2, -4.6 | [-6.9, -1.8] | [-6.8, -1.8] |
| exp32 direct16 - continued, hotpot_minilm6 | +2.4 | [0.7, 4.1] | 0.00818 | 0.0818 | +1.8, +2.8, +2.5 | [0.4, 4.5] | [0.5, 4.2] |
| exp32 direct16 - continued, minilm6 | +2.6 | [0.6, 4.7] | 0.01462 | 0.1316 | +4.6, +0.7, +2.5 | [-0.4, 5.5] | [-1.0, 6.2] |
| exp32 direct16 - continued, minilm12 | +4.1 | [2.2, 6.1] | 0.00004 | 0.0006 | +4.9, +5.0, +2.5 | [1.6, 6.7] | [1.4, 6.9] |
| exp32 direct16 - continued, tinybert | +7.1 | [4.6, 9.5] | 0.00001 | 0.0003 | +6.3, +6.3, +8.6 | [4.2, 10.1] | [4.0, 10.1] |
| exp32 direct16 - continued, electra | -1.4 | [-2.6, -0.1] | 0.04129 | 0.2890 | +0.1, -1.9, -2.4 | [-3.4, 0.7] | [-3.9, 1.1] |
| exp26 gold answers (e_bridge) - no answer (e_only) | +13.3 | [9.4, 17.3] | 0.00001 | 0.0003 | +13.6, +13.9, +12.5 | [9.3, 17.4] | [9.3, 17.4] |
| exp26 gold answers (e_bridge) - iteration (e_iter) | -2.7 | [-6.9, 1.4] | 0.20968 | 0.7669 | -2.4, -2.9, -2.9 | [-7.0, 1.5] | [-7.0, 1.5] |
| exp27 residual - q_only | +3.5 | [2.4, 4.7] | 0.00001 | 0.0003 | +3.3, +3.6, +3.5 | [2.3, 4.8] | [2.3, 4.7] |
| exp27 residual - rule | +2.1 | [0.9, 3.3] | 0.00032 | 0.0038 | +1.8, +2.9, +1.6 | [0.5, 3.6] | [0.6, 3.6] |
| exp27 residual - concat | -16.0 | [-20.4, -11.7] | 0.00001 | 0.0003 | -16.4, -16.5, -15.2 | [-20.5, -11.5] | [-20.5, -11.5] |
| exp27 residual - residual_nopenalty | -12.0 | [-14.6, -9.3] | 0.00001 | 0.0003 | -11.4, -13.3, -11.2 | [-14.9, -9.0] | [-15.0, -8.9] |
| exp34 repair gain (labels name the pick) - 5-point mark | -0.8 | [-1.9, 0.3] | 0.14233 | 0.7116 | -0.8 | one seed | one seed |
| exp34 AUC leave-one-out score - AUC position only | -21.1 | [-27.2, -14.9] | 0.00001 | 0.0003 | -21.1 | one seed | one seed |

AUC row: points of AUC. Outside the family:

| Difference | Points | CI | p (uncorrected) |
|---|---|---|---|
| exp34 repair gain itself (cannot be negative) | +4.2 | [3.1, 5.3] | 0.00001 |
| exp27 concat - e_iter | +7.6 | [4.7, 10.8] | 0.00001 |
| exp27 residual_nopenalty - concat | -4.1 | [-7.5, -0.7] | 0.02227 |
| exp27 concat - concat_wrong | +12.0 | [8.8, 15.1] | 0.00001 |
| exp32 continued - full, hotpot_minilm6 | -0.8 | [-2.5, 1.0] | 0.38174 |
| exp32 continued - full, minilm6 | -0.4 | [-2.5, 1.7] | 0.76142 |
| exp32 continued - full, minilm12 | +0.7 | [-1.4, 2.9] | 0.53661 |
| exp32 continued - full, tinybert | +0.4 | [-1.3, 2.0] | 0.69922 |
| exp32 continued - full, electra | -2.9 | [-4.9, -1.0] | 0.00354 |
| exp21 iterative full - one-shot, exact set | +14.4 | [9.9, 19.1] | 0.00001 |
| exp21 iterative full - one-shot, recall@5 | +3.5 | [0.2, 6.9] | 0.04712 |
| exp23 iterative full - one-shot, exact set | +4.7 | [-2.3, 11.8] | 0.20234 |
| exp23 iterative full - one-shot, recall@5 | +3.8 | [-3.4, 11.3] | 0.32563 |

All seeds of an arm share the same training questions, so no interval covers a new training sample.

## 2. Minimum detectable difference

80% power, two-sided, first Holm step of 3 comparisons. Fixed seeds / new seeds, in points.

| Questions | 1 seed | 3 seeds | 5 seeds | 10 seeds |
|---|---|---|---|---|
| two-hop, exp32 small models: 718 (exp31) (333 groups) | 4.6 / 5.8 | 3.6 / 4.1 | 3.4 / 3.7 | 3.2 / 3.4 |
| two-hop, exp32 small models: 1037 (exp35) (449 groups) | 3.8 / 5.1 | 3.0 / 3.6 | 2.8 / 3.2 | 2.7 / 2.9 |
| two-hop, exp32 small models: 1156 (exp25) (186 groups) | 4.2 / 5.4 | 3.3 / 3.8 | 3.1 / 3.4 | 2.9 / 3.1 |
| two-hop, exp32 small models: 2417 (dev) (544 groups) | 2.9 / 4.5 | 2.3 / 3.0 | 2.2 / 2.6 | 2.0 / 2.3 |
| 3-4 hops, exp27: 718 (exp31) (333 groups) | 6.7 / 7.2 | 5.5 / 5.7 | 5.3 / 5.4 | 5.1 / 5.1 |
| 3-4 hops, exp27: 1037 (exp35) (449 groups) | 5.5 / 6.0 | 4.5 / 4.7 | 4.3 / 4.4 | 4.1 / 4.2 |
| 3-4 hops, exp27: 1156 (exp25) (186 groups) | 7.7 / 8.1 | 6.3 / 6.5 | 6.0 / 6.1 | 5.8 / 5.8 |
| 3-4 hops, exp27: 2417 (dev) (544 groups) | 5.5 / 6.0 | 4.5 / 4.7 | 4.3 / 4.4 | 4.1 / 4.2 |

Simulated power at the formula's value: 0.79.

Exp35's registered rule (lead of 1.5 or more in 3 of 4 models), if the true lead is the same in all four:

| True lead | P(pass) |
|---|---|
| 0.0 | 0.00 |
| 0.5 | 0.02 |
| 1.0 | 0.10 |
| 1.5 | 0.31 |
| 2.0 | 0.63 |
| 2.5 | 0.87 |
| 3.0 | 0.97 |
| 4.0 | 1.00 |

## 3. Times

```
seconds on one T4, FP32, batch 16. score = the seed-0 direct16 task, whose model was already fitted
  tinybert  question-only fit    50  evidence fit    40  scoring 718 questions   50  ->   453 pairs/s trained,   848 passes/s scored
  minilm6   question-only fit   218  evidence fit   300  scoring 718 questions  120  ->    60 pairs/s trained,   353 passes/s scored
  minilm12  question-only fit   402  evidence fit   570  scoring 718 questions  210  ->    32 pairs/s trained,   202 passes/s scored
  electra   question-only fit  1197  evidence fit  1653  scoring 718 questions  625  ->    11 pairs/s trained,    68 passes/s scored
  1.12 h  exp25_oracle_bridge/results/run.json
  0.66 h  exp26_answer_control/results/run.json
  4.41 h  exp27_null_residual/results/run.json
  5.98 h  exp31_retained_gain/results/run_small.json
  7.49 h  exp31_retained_gain/results/run_electra.json
  2.69 h  exp32_direct_lowrank/results/run_small.json
  3.65 h  exp32_direct_lowrank/results/run_electra.json
ESTIMATE: 19938 questions, 46613 states; 56M tokens per epoch with paragraphs shared across hops, 124M without
  e5-small (speed of MiniLM-L12: same layers and width)
      epoch_h_fp32 2.0
      epoch_h_fp16 1.0
      epoch_h_fp32_naive 4.5
      eval_dev_min 3.1
      thousand_questions_min 6.1
      one_arm_3_seeds_plus_rate_search_h [4.6 8.7]
      three_arms_3_seeds_plus_rate_search_h [13.7 26. ]
  e5-base (speed of ELECTRA-base: same layers and width)
      epoch_h_fp32 5.9
      epoch_h_fp16 3.0
      epoch_h_fp32_naive 13.1
      eval_dev_min 9.4
      thousand_questions_min 17.8
      one_arm_3_seeds_plus_rate_search_h [12.3 24.2]
      three_arms_3_seeds_plus_rate_search_h [37.  72.5]
```

The part under ESTIMATE rests on the assumptions named in `times.py`. fp16 is assumed to double the speed.

## 4. Checks on saved rankings

```
== A. exp31/32, 718 questions: where is the last missing support when the exact set fails?
  hotpot_minilm6  full     {'exact': 66.9, 'missed_support_is_next': 30.8, 'within_next_3': 59.5, 'exact_with_one_extra_pick': 77.1, 'seeds_any': 71.0, 'seeds_all': 63.4, 'seed_mean': 66.9}
  hotpot_minilm6  direct16 {'exact': 68.4, 'missed_support_is_next': 39.2, 'within_next_3': 67.0, 'exact_with_one_extra_pick': 80.8, 'seeds_any': 75.9, 'seeds_all': 60.6, 'seed_mean': 68.4}
  minilm6         full     {'exact': 64.5, 'missed_support_is_next': 29.3, 'within_next_3': 52.9, 'exact_with_one_extra_pick': 74.9, 'seeds_any': 68.1, 'seeds_all': 61.1, 'seed_mean': 64.5}
  minilm6         direct16 {'exact': 66.7, 'missed_support_is_next': 36.7, 'within_next_3': 63.6, 'exact_with_one_extra_pick': 78.9, 'seeds_any': 75.6, 'seeds_all': 58.1, 'seed_mean': 66.7}
  minilm12        full     {'exact': 61.7, 'missed_support_is_next': 27.4, 'within_next_3': 43.2, 'exact_with_one_extra_pick': 72.2, 'seeds_any': 66.0, 'seeds_all': 57.2, 'seed_mean': 61.7}
  minilm12        direct16 {'exact': 66.6, 'missed_support_is_next': 37.6, 'within_next_3': 66.4, 'exact_with_one_extra_pick': 79.2, 'seeds_any': 75.3, 'seeds_all': 56.8, 'seed_mean': 66.6}
  tinybert        full     {'exact': 26.7, 'missed_support_is_next': 16.0, 'within_next_3': 33.4, 'exact_with_one_extra_pick': 38.4, 'seeds_any': 29.9, 'seeds_all': 23.8, 'seed_mean': 26.7}
  tinybert        direct16 {'exact': 34.2, 'missed_support_is_next': 17.8, 'within_next_3': 41.0, 'exact_with_one_extra_pick': 45.9, 'seeds_any': 41.2, 'seeds_all': 26.7, 'seed_mean': 34.2}
  electra         full     {'exact': 60.7, 'missed_support_is_next': 27.4, 'within_next_3': 49.5, 'exact_with_one_extra_pick': 71.5, 'seeds_any': 67.8, 'seeds_all': 53.2, 'seed_mean': 60.7}
  electra         direct16 {'exact': 56.5, 'missed_support_is_next': 32.3, 'within_next_3': 61.9, 'exact_with_one_extra_pick': 70.5, 'seeds_any': 65.0, 'seeds_all': 47.9, 'seed_mean': 56.5}
== B. five models, full: shared errors
{
 "any_of_5_seed0": [
  82.5,
  78.9,
  85.8
 ],
 "any_of_4_strong_seed0": [
  82.0,
  78.5,
  85.5
 ],
 "best_single": 67.5,
 "all_wrong_all_models_and_seeds": [
  14.5,
  11.4,
  17.8
 ],
 "independent_any4": 98.2,
 "phi": {
  "hotpot_minilm6-minilm6": 0.53,
  "hotpot_minilm6-minilm12": 0.54,
  "hotpot_minilm6-tinybert": 0.3,
  "hotpot_minilm6-electra": 0.48,
  "minilm6-minilm12": 0.68,
  "minilm6-tinybert": 0.35,
  "minilm6-electra": 0.59,
  "minilm12-tinybert": 0.41,
  "minilm12-electra": 0.62,
  "tinybert-electra": 0.36
 },
 "phi_same_model_two_seeds": {
  "hotpot_minilm6": 0.88,
  "minilm6": 0.9,
  "minilm12": 0.88,
  "tinybert": 0.9,
  "electra": 0.8
 },
 "any_of_full_direct_continued_seed0": {
  "hotpot_minilm6": [
   67.5,
   68.0,
   75.2
  ],
  "minilm6": [
   65.0,
   68.0,
   75.2
  ],
  "minilm12": [
   60.0,
   68.1,
   74.4
  ],
  "tinybert": [
   26.3,
   33.8,
   40.1
  ],
  "electra": [
   60.7,
   57.7,
   67.7
  ]
 }
}
== C. exp26 picks (3-4 hops, 3 seeds): vote, agreement as an error signal
gold set recoverable (some arm and seed right) for 72.0 % of questions
   gold_known 72.0
   e_iter single seeds [50.8, 49.2, 50.9]
   passage vote of 3 seeds 51.4
   vote unknown 3
   vote - mean seed [1.1, 0.4, 1.8]
   any seed right (oracle) [57.1, 51.0, 62.7]
   by seeds with the same set {1: [45, 14.1], 2: [322, 23.0], 3: [789, 63.5]}
   AUC of seed disagreement for seed 0 error [0.674, 0.648, 0.7]
   AUC of one-shot vs iterative disagreement, seed 0 [0.696, 0.657, 0.732]
   oracle choice between one-shot and iterative, seed 0 [50.8, 38.8, 61.7]
   oracle one-shot, iterative, answers, seed 0 67.3
   3 hops, e_iter failures whose gold is known 671 of 1535 first wrong pick at {1: 16, 2: 180, 3: 475} number wrong {1: 570, 2: 97, 3: 4}
   4 hops, e_iter failures whose gold is known 81 of 189 first wrong pick at {1: 1, 2: 11, 3: 15, 4: 54} number wrong {1: 63, 2: 18}
== D. exp25 one-step accuracy at later hops (question-step means, 3 seeds)
   q_only {3: 53.0, 4: 40.0}
   q_bridge {3: 55.7, 4: 49.6}
   e_only {3: 49.5, 4: 37.0}
   e_bridge {3: 58.5, 4: 55.5}
   e_gold {3: 62.1, 4: 61.3}
== E. exp10 iterative selector (exp09), 1,273 questions of 2-3 supports, gold flags from exp34
   2 {'n': 935, 'exact': 72.6, 'first_wrong_pick': {1: 8.8, 2: 18.6}, 'wrong_count': {1: 23.9, 2: 3.5}}
   3 {'n': 338, 'exact': 52.7, 'first_wrong_pick': {1: 3.0, 2: 16.0, 3: 28.4}, 'wrong_count': {1: 35.5, 2: 10.9, 3: 0.9}}
   AUC for 'this exact set is wrong': {'last_pick_score': [0.686, 0.65, 0.717], 'lowest_pick_score': [0.705, 0.671, 0.737], 'next_pick_score_high': [0.715, 0.686, 0.744], 'drop_to_next_pick': [0.817, 0.792, 0.84], 'number_of_supports': [0.588, 0.555, 0.621], 'overlap with one-shot': [0.695, 0.662, 0.726], 'lowest_pick_score, 2 supports': 0.682, 'lowest_pick_score, 3 supports': 0.693}
   exact set when answering only the x% with the largest drop: {25: 96.9, 50: 89.3, 75: 78.3, 100: 67.3}
   {'AUC drop, test split': 0.846, 'AUC drop, holdout': 0.804, 'AUC drop, 2 supports': 0.83, 'AUC drop, 3 supports': 0.742}
   {'failures with a right first pick that one extra pick completes (points)': [8.6, 7.0, 10.3], 'of these, the lowest-scored pick is the wrong one': 82.6, 'swap lowest pick for pick k+1 when drop < t, t chosen on holdout': {'t': -9.18, 'holdout_gain': 0.0, 'test_gain': [0.0, 0.0, 0.0], 'always_swap': -60.3}}
   {'exact_between': [44.6, 60.8], 'iterative': 67.3, 'oracle_choice_at_most': 83.5}
   {'cases': 215, 'second_choice_is_support': 74, 'recovered': 53}
   exp33 saved {'b_eval': {'n': 1946, 'all_questions': 2000, 'recall5_all': 0.8665, 'exact_k': 0.6901336073997945, 'found_k_plus_1': 0.8052415210688592, 'wrong_first': 0.06474820143884892, 'already_rescued': 0.018499486125385406, 'room': 0.046248715313463515}}
```

The saved data cannot tell: which support is missing in exp31 and exp32 (only the rank of the last support was kept); the gold set of the 28% of exp26 questions no arm solved; anything about other encoders, larger pools or a learned stop.
