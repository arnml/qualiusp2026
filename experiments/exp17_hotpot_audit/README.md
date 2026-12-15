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
