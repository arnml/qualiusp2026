Adversarial pre-run review. Read-only; do not modify files or run anything long. Read experiments/exp30_beam_rejection/PROTOCOL.md, exp30_kaggle.py and test_code.py, plus experiments/exp27_null_residual/exp27_kaggle.py and README.md for what it reuses.
Your role: argue for the NULL, and against this being a contribution. Find:
1. Any unfairness between arms, leak, or bug (items, order, steps, caching, truncation, beam merging/pruning, ties, the per-system choice of score form).
2. Problems in the decision rule (margin, power, multiplicity, opponents missing).
3. Explanations a positive result would not rule out, and the cheap check that would.
4. Prior work that already trains a next-passage scorer to reject every extension of a wrong chain, or otherwise makes this not new.
5. Concrete changes to make BEFORE running, ranked, with exact edits.
Max ~60 lines, condensed, specific file:line references.
