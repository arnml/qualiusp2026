# Experiment 19: format, name or relation?

[Protocol](PROTOCOL.md) registered at 9d1e9ee before any fit or score, after an [adversarial review](../reviews/codex_exp19_controls.md). Run on 2026-12-22 on a free Colab T4 (about two hours), notebook [exp19_colab.ipynb](exp19_colab.ipynb).

## Result

| Test | Estimate (97.5% CI) | Registered decision |
|---|---|---|
| P1, content beyond format: evidence − mismatched, final-support top-1 | +19.3 points [14.4, 24.4], seeds +21.1, +15.4, +21.3 | supported |
| P2, relation beyond names: role accuracy | 57.6% [51.2, 64.0], chance 50% | supported |

**P2 passed its rule, but we do not claim use of the relation.** The rule compared accuracy with chance only. The mismatched control, which never saw useful evidence, reaches 58.9%. Evidence minus mismatched is −1.3 points [−3.2, 0.7] and evidence minus question-only is +2.3 [0.5, 4.0] (exploratory, 95%, [contrasts.py](contrasts.py)). All four versions are right for 6.4% of items, against 6.25% by guessing, and accuracy depends on sentence order (43.4% and 71.8%). Giving the controls no decision rule was a design weakness.

| Mean of three seeds (%) | Question-only | Mismatched | Evidence | Rank 2 | Vectors only |
|---|---|---|---|---|---|
| Final support, correct passages | 35.7 | 58.5 | 77.8 | 71.0 | 36.4 |
| Final support, bridge names only | 71.7 | 69.6 | 72.9 | 75.9 | 71.7 |
| Final support, no prefix | 69.8 | 68.7 | 67.8 | 69.4 | 69.8 |
| Recall@5, iterative | 51.8 | 69.3 | 83.7 | 79.5 | 52.9 |
| Recall@5, one-shot | 82.1 | 79.5 | 79.0 | 79.5 | 82.1 |
| Share of the iterative recall@5 gap | 0 | 54.7 [43.7, 65.9] | 100 | 86.9 [80.5, 93.2] | 3.4 [1.5, 5.4] |

- P1 mixes a benefit of correct passages for the evidence model (+9.9 over no prefix) and a cost for the mismatched model (−10.2). Against the question-only control without a prefix, the evidence model gains 7.9 points [2.8, 13.3] and the rank-2 update 1.2 [−4.5, 6.9].
- The rank-2 update does better with the bridge names alone than with the full passages (4.9 points [1.6, 8.3]). The evidence model does the opposite (4.9 [1.5, 8.5]).
- Iterative evidence-conditioned selection against one-shot question-only selection: +1.6 points of recall@5 [−2.9, 6.2]. Rank 2: −2.6 [−7.2, 1.9].

## Why do the controls score the same? (exploratory)

- [role_signal.py](role_signal.py) averages out mention order. Exchanging the roles moves the score the right way in 79% of items for the evidence model, 79% for the mismatched model and 74% for the question-only model. The signal was present before training with evidence and is small.
- Training with evidence strengthened name matching and not the role. Naming one person moves the score by 3.8 logits in the question-only model and 6.4 in the evidence model. Exchanging roles moves it by 0.25 and 0.14 (difference −0.11 [−0.20, −0.02]).
- The training data rarely need the role. The earlier passage names the next support and a competing candidate, by title, in 31 of 1,338 steps (2.3%), and in 2.8% over all MuSiQue training steps ([name_competitors.py](name_competitors.py)).
- The direction is consistent within a relation: near 100% for most and near 0% for *painted* and *led*. A bias attached to single verbs could therefore produce part of the signal.

**Priors.** We expected P1 to pass (80%) with 5 to 15 points, and got more. We expected P2 to fail or stay below 60% (75%): the estimate is below 60% but the interval is not. We expected a format share of at least 70% and got 55%.

## Checks and deviations

- Before the fits, the mismatched pairs were compared with the evidence pairs: 18,101 pairs with the same passages, labels and questions, the same 1,214 prefixes, and none of the 9,763 later-step pairs with its original prefix.
- `raw.jsonl` was copied from Colab and its SHA-256 matched (6b9e993931545d65151a26d3f0f17979648ac6659c584743280f8e406c24b85d). The registered analysis was run again locally with the same estimates.
- No deviation from the protocol. The first Colab session disconnected before Drive was connected, so nothing had been fitted or scored.

## Reproduction

    uv run --frozen python analyze.py results/raw.jsonl
    uv run --frozen python contrasts.py results/raw.jsonl

[run.json](results/run.json) has the software versions and model hashes. The fitted models stay on Drive in `exp19_9d1e9ee`.
