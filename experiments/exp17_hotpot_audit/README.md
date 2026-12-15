# Exp17 — HotpotQA exclusion audit

[Registration at 8e7ecc2](PROTOCOL.md) · [Adversarial review](../reviews/codex_exp17_hotpot.md) · [Pinned T4 notebook](https://colab.research.google.com/github/arnml/qualiusp2026/blob/9885773ee7d63a90803557055a23ccec6965b3ac/experiments/exp17_hotpot_audit/exp17_colab.ipynb)

## Prior exposure

Exp16 excluded the 1,400 IDs in the earlier HotpotQA manifests. Exp05 sampled an additional 4,000 validation questions programmatically. Replaying the sampler against revision 1908d6a reproduced the exact order of the cached IDs. Exp07 fitted a separate scorer using this pool with A1 frozen. Exp16 initialized from A1. Prior use limits independence. We found no evidence of direct training on these validation labels by the exp16 rankers.

## Retrospective sensitivity

Columns count full-support successes during iterative inference at the original cutoff. Intervals use the exp17 bootstrap seed. The original full-sample interval in exp16 used a different random stream.

| Exp16 test subset | n | Control | Graft | Full | Recovery [95% CI] |
|---|---:|---:|---:|---:|---|
| All | 1,000 | 839 | 932 | 940 | 92.1% [81.7, 102.7] |
| Earlier pool | 665 | 561 | 623 | 627 | 93.9% [82.8, 105.5] |
| Outside pool | 335 | 278 | 309 | 313 | 88.6% [66.7, 113.2] |

The outside-pool gain over the iterative control was 31/335. One-shot selection succeeded on 311/335. The difference between subsets may reflect difficulty. The 98 outside-pool tuning questions provided only five net successes in the denominator, with 157 nonpositive draws in 5,000 resamples. No subset decision rule was applied.

Run the following here to reproduce [sensitivity.json](results/sensitivity.json) from exp16 compact vectors.

    uv run --frozen python analyze.py

## Prospective evaluation

The [allocation](split_ids.json) excludes the original manifests, the [pool](pool_ids.json) and both exp16 splits. Of 1,572 remaining IDs, 150 were assigned to checks and 700 to evaluation. The other 722 are outside this study. The active account required the registered refit branch with verified A1. This exercise tests new IDs on the same dataset with one fitted update.

### Registered decision — passed on 2026-12-15

The original checkpoints could not be verified on the mounted Drive. We refitted all three models once on a Colab T4 under the registered fallback, using PyTorch 2.14.1+cu130, Transformers 5.24.1 and NumPy 2.4.6. The [compact outcomes](results/hits.json) include the code revision, versions and SHA-256 of each fitted model. No changes to the registered split or analysis were needed.

| Split | Iterative control | Rank 2 | Full | Full minus control, points (95% CI) | Recovery (95% CI) |
|---|---:|---:|---:|---:|---:|
| Tuning (150) | 122 | 138 | 143 | 14.0 [8.7, 20.0] | 76.2% [47.8, 100] |
| Test (700) | 577 | 654 | 663 | 12.3 [9.7, 15.0] | 89.5% [78.8, 100] |

The tuning gap exceeded five points. Random and seed-noise recovery were 9.5% and 4.8%, both below half the observed tuning recovery. The graft gained 10.7 points on tuning and 11.0 on test. Neither split had a nonpositive denominator in 5,000 paired draws. The test gap was positive throughout its interval, recovery exceeded 80% and its lower bound exceeded 50%.

One-shot selection succeeded on 658/700, compared with 654/700 for the graft. These data support recovery under iterative inference. They do not establish an advantage over one-shot selection, semantic use of evidence, or the causal effect of earlier exposure. The refit and sample both changed.

Reproduce [the decision](results/results.json) from this directory. Each vector encodes successes in manifest order, most significant bit first, with zero padding on the right.

    uv run --frozen python analyze.py results/hits.json
