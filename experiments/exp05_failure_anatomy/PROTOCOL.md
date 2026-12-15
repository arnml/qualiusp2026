# Exp05 — retrospective protocol record

Reconstructed 2026-12-15 after outcomes were known. This file cannot establish preregistration. See the [original report](README.md) and Git history for evidence available at the time.

## Question

Which supporting paragraphs does the frozen A1 miss?

## Design and splits

Exclude the 1,000 development and 400 test IDs from HotpotQA validation. Sample 4,000 remaining questions without replacement in dataset order with NumPy seed 0. Compare with development separately.

## Metrics and interpretation

Describe top-three failures, lexical overlap and title links. There was no confirmatory decision rule. This pool was later reused in exp07.

## Resources and expectations

One frozen-model scoring pass per pair, CPU, no reader calls. An unnamed bridge may be difficult to retrieve from the original question alone. This expectation is reconstructed. No additional numerical prior or decision threshold is inferred.
