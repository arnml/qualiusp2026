# Experiment 31: how much of the gain over one-shot selection does a low-rank graft keep?

**Result: the rank-16 graft keeps the gain.** In all five models the iteratively trained selector finds the exact
evidence set more often than the question-only selector in one shot, and the rank-16 graft stays within 3 points of it.
Registered rules in [PROTOCOL.md](PROTOCOL.md). This is a measurement, not a new method.

## Run

Registered at 047bb48 after a [Codex pre-run review](../reviews/exp31b_prerun_codex.md) of the design. Two Kaggle T4
kernels, 718 questions (707 two-hop) in 333 linked groups, 3 seeds. Raw outcomes and run manifests are in
[results/](results/). The raw file hashes match the manifests; `results.json` is the output of the registered
`analyze.py`.

## Verdicts by the registered rules

| Claim | Verdict |
|---|---|
| Gain over one-shot selection (gate) | passes in all 5 models |
| Rank 16 keeps the full model's exact sets (within 3 points) | **holds across models** |
| Rank 16 adds over rank 2 and over rank 2 plus random directions | **holds across models** |
| Rank 2 still gains over one-shot selection | **holds across models** |
| Iteration is needed (iterative over the same weights in one shot) | **holds across models** |
| Rank 2 loses more than 3 points to the full model | **contradicted**: passes in 2 models, inconclusive in 2, fails in TinyBERT |

## Exact evidence sets (%, mean of 3 seeds)

One shot is the question-only selector with no earlier passage. The other columns are iterative selection.

| Model | One shot | Question-only | Rank 2 | Rank 2 + random | Rank 16 | Full |
|---|---|---|---|---|---|---|
| MiniLM-L6, exp19 checkpoints | 55.1 | 29.6 | 62.0 | 61.7 | 65.7 | 66.9 |
| MiniLM-L6 | 38.5 | 41.7 | 62.0 | 62.0 | 64.2 | 64.5 |
| MiniLM-L12 | 40.9 | 38.3 | 56.2 | 56.1 | 60.9 | 61.7 |
| TinyBERT-L2 | 14.3 | 18.5 | 25.1 | 25.0 | 26.6 | 26.7 |
| ELECTRA-base | 41.0 | 28.2 | 54.1 | 54.1 | 59.1 | 60.7 |

## Registered contrasts (points, 95% interval over linked groups)

| Model | Full − one shot | Rank 16 − full | Rank 2 − full | Rank 2 − one shot | Rank 16 − rank 2 |
|---|---|---|---|---|---|
| MiniLM-L6, exp19 | +11.8 [7.0, 16.5] | −1.2 [−1.9, −0.5] | −4.9 [−7.1, −2.7] | +6.9 [1.9, 11.7] | +3.7 [1.8, 5.7] |
| MiniLM-L6 | +26.0 [20.2, 31.9] | −0.3 [−0.8, 0.3] | −2.5 [−4.0, −1.0] | +23.5 [17.6, 29.6] | +2.2 [0.8, 3.6] |
| MiniLM-L12 | +20.8 [16.0, 25.9] | −0.8 [−1.5, −0.2] | −5.5 [−8.0, −3.2] | +15.4 [10.3, 20.6] | +4.7 [2.7, 6.9] |
| TinyBERT-L2 | +12.4 [7.8, 17.3] | −0.2 [−0.5, 0.1] | −1.7 [−2.8, −0.5] | +10.8 [6.2, 15.5] | +1.5 [0.4, 2.5] |
| ELECTRA-base | +19.7 [15.2, 24.4] | −1.6 [−2.3, −0.9] | −6.6 [−8.6, −4.6] | +13.1 [8.4, 18.1] | +5.0 [3.2, 6.8] |

Share of the full model's gain over one shot that is kept (ratio of mean differences, descriptive): rank 16 90% to 99%,
rank 2 59% to 91%.

## What it supports

On these two-hop questions, a rank-16 change to each weight matrix of the question-only selector (biases and
normalization taken in full) carries nearly all of what iteratively trained selection gains over one-shot selection, in
five small cross-encoders. Components 3 to 16 matter: random directions of the same size do not replace them.

## What it does not support

- **A new method.** The graft is extracted from a model that was already fine-tuned in full. It saves no training.
- **Longer chains.** 707 of the 718 questions have two hops.
- **That a relation is used.** An exact-set gain can come from names (exp19, exp21).
- **Untouched questions.** Exp14 scored many of them on recall@5 with refits of the same recipe. No model here was
  fitted on them.
- **Independent models.** One dataset, one recipe, four public models from one publisher; two of the five are MiniLM-L6.
- **A fixed share of width.** Rank 16 is a much larger share of TinyBERT's matrices than of ELECTRA's.
- **Comparable baselines.** TinyBERT's one-shot selector finds only 14.3% of exact sets.

The exact set was chosen because recall@5 hid this gain in exp21, after that outcome had been seen. This experiment
tests it on other questions, but recall@5 results elsewhere in this repository should not be read as showing no gain.

## Priors

All five claims with a prior passed as predicted except *rank 2 loses* (40%), which was contradicted: *gain in
hotpot_minilm6* 80%, *gain in at least three models* 65%, *rank 16 keeps* 55%, *rank 16 adds* 50%, *rank 2 still gains*
50%, *iteration needed* 65%.
