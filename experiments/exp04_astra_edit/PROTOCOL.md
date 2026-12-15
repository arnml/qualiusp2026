# Exp04 — retrospective protocol record

Reconstructed 2026-12-15 after outcomes were known. This file cannot establish preregistration. See the [original report](README.md) and Git history for evidence available at the time.

## Question

Can model-directed editing compress A1 or repair A0?

## Design and splits

Follow the staged compression and repair tracks in [DESIGN.md](DESIGN.md), including its amendments. Preserve the 1,000 development and 400 test IDs and matched-compute pruning comparisons.

## Metrics and interpretation

Compare support retention, FLOPs and parameter count. The original stage-specific continuation and stopping rules in DESIGN.md govern. Repair stopped after R1.

## Resources and expectations

Compression stages allowed 5, 10 and 50 forward passes. See [FINDINGS.md](FINDINGS.md) for the independent editor runs and limits. Compression could exploit redundancy. The exp03 probe gave limited reason to expect repair. This expectation is reconstructed. No additional numerical prior or decision threshold is inferred.
