# Exp17 — HotpotQA exclusion audit and independent evaluation

This is a new registration after seeing exp16 summaries and ID overlaps. Earlier work is immutable. We know 202/300 tuning and 665/1,000 test IDs occurred in exp05's 4,000-question exploratory pool, also used by exp07's separate scorer. This is prior exposure, not demonstrated training leakage into the exp16 models.

## Question and prior

Does the rank-2 graft recover the iterative gap on HotpotQA questions outside all those sets? Expect a positive gap and recovery near 0.9, but a small gap can make the ratio unstable. Same family, HotpotQA-adapted A1 and one seed limit generalization. No claims of superiority over one-shot or semantic chain-following.

## Split and budget

Pinned exp16 HotpotQA validation parquet, 7,405 IDs. Remove the union of exp02–07 manifests (original 1,400), exp05 pool (cached ordered IDs reproduced from exp05 sampler, committed as pool_ids.json), exp16 hp_tune and hp_test. Sort remaining 1,572 by SHA256 of UTF-8 'exp17:' plus ID. Freeze first 150 for tuning checks only, next 700 for test, leave 722 unscored. No replacement or peeking. One free Colab T4, up to four GPU hours, no paid APIs. Reuse exp16 HotpotQA checkpoints if provenance verified from exp16 Drive run and recorded hashes. Otherwise refit all three once with unchanged exp16 script from verified A1 (iter and ctrl seed 0, ctrl seed 1), record versions and branch. Do not mix runs. Stop if inputs unavailable.

## Fixed analysis

Use exp16 inference, full support within |gold|+1, fixed rank 2 per matrix, full vector updates. Tuning gate: iterative full minus iterative control >=0.05, random and seed-noise graft recovery each strictly below half of real recovery. Report gate failures. Test metric = (graft minus control)/(full minus control), all iterative. Paired percentile bootstrap, 5,000 question draws, NumPy default_rng(17), same indices for gap and ratio. Assign zero to nonpositive denominators in resamples. Require positive lower 95% gap bound. If either gap gate fails report not testable. Failed controls count as failure. Otherwise pass only if recovery >=0.80 and lower 95% bound >0.50. A point above threshold with inadequate precision is inconclusive. No optional stopping. Report one-shot control descriptively. This is one new primary, outside the dissertation's later locked family.

## Separate retrospective sensitivity

Using exp16 compact hits, report all, pool-overlap and complement for tuning and test with the same paired interval procedure reset per subset. No threshold decisions, independent replication claims or new model selection. Publish even if Colab unavailable. No outcome-dependent changes to exp17. Record deviations in the report.

## Before scoring, following adversarial review

Fail controls also if real tuning recovery is nonpositive. Use exp16 configs g_rand_r2 (seed 0 norm-matched Gaussian factors) and g_noise_r2 (ctrl seed 1 minus ctrl seed 0, truncated, including its own vector changes). Report counts, absolute gain, gap and ratio intervals and number of nonpositive resamples out of 5,000. IDs are literal strings. Git pins manifests and code, the generator pins SHA256 of inputs, and output records all model hashes. This tests one run on new IDs within the same source. No inference about the causal effect of exposure.
