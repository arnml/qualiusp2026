Adversarial pre-run review. Read-only; do not modify files or run anything long. Read experiments/exp31_repair_across_models/PROTOCOL.md, exp31_kaggle.py, analyze.py and test_code.py, plus experiments/exp21_benefit_by_rank/PROTOCOL.md and README.md, exp19_evidence_controls/README.md, and exp12_matched_control/train.py and data.py for what it reuses.
Your role: argue for the NULL, and against this being a contribution. Find:
1. Any bug, leak or mismatch (pairs, tokenization and truncation per model, state_dict loading, grafts, ranking, record fields).
2. Problems in the gate and decision rules; ways a test passes or fails for arithmetic reasons rather than the claim. In particular whether "mostly repair" is true by construction.
3. Alternative explanations, and the cheap check that separates them.
4. Prior work that already shows this.
5. Concrete changes to make BEFORE running, ranked, with exact edits.
Max ~60 lines, condensed, specific file:line references.
