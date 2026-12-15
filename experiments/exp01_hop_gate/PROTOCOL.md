# Exp01 — retrospective protocol record

Reconstructed 2026-12-15 after outcomes were known. This file cannot establish preregistration. See the [original report](README.md) and Git history for evidence available at the time.

## Question

Can a second-hop threshold reduce the context selected by Noise-Gate?

## Design and splits

Use HotpotQA distractor, the 1,000-question development sample for thresholds and the original 400 test questions. Compare the embedding rules at matched support recall.

## Metrics and interpretation

Report full-support recall, prompt tokens and precision. Five deliberately selected examples are a pipeline check only.

## Resources and expectations

CPU embedding sweep and five pilot answers. The motivating expectation was that a second pass could recover bridge passages. This expectation is reconstructed. No additional numerical prior or decision threshold is inferred.
