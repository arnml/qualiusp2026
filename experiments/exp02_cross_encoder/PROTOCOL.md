# Exp02 — retrospective protocol record

Reconstructed 2026-12-15 after outcomes were known. This file cannot establish preregistration. See the [original report](README.md) and Git history for evidence available at the time.

## Question

How much prompt context can a small reranker save?

## Design and splits

Compare the MS MARCO model A0, small-data A2 and full-training A1 using the exp01 split. Select thresholds on development questions. Evaluate top-k and threshold rules against sending ten paragraphs.

## Metrics and interpretation

Report tokens, full-support recall and reader F1 on 400 test questions. No equivalence margin was registered.

## Resources and expectations

A2 uses 50 or 200 training questions. A1 uses one epoch over HotpotQA train on Colab. Reader comparison covers five contexts per test question. A learned relevance score might separate support from distractors better than cosine similarity. This expectation is reconstructed. No additional numerical prior or decision threshold is inferred.
