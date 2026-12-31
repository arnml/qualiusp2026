# Exp34: pre-run adversarial review (Codex, read-only, 2026-12-31)

Run before any rescoring.

## Changes made

1. Spotting is now measured on every question whose k picks are not the supports (first pick wrong included), with a
   position-only baseline (a later pick is worse) that the leave-one-out score must also beat.
2. Added, descriptive: recovered when the pick to drop is the one the score ranks lowest, not the one the labels name.
3. Both marks must also hold on `test` alone, which shares no sub-question with the training questions.
5. A failed replay check now writes the check only.

Not changed: 4 (batch-wide truncation fallback: rare, and a real rerun would do the same) and 6 (stated as a limit).

## Review

Two passes would still leave open whether the selector can repair its own mistakes. Six pre-run findings:

1. **Pick position leaks the spotting label.** Every eligible two-support case has a correct first pick and a wrong second pick. A scorer that always gives the first pick a higher score gets AUC 1.0 on that stratum without reading either passage. Compare against a position-only baseline by hop count. [Case filter](/C:/code/qualiusp2026/experiments/exp34_repair_check/check.py:21) · [Spotting metric](/C:/code/qualiusp2026/experiments/exp34_repair_check/check.py:45)
2. **Both gates can pass while the combined policy yields zero repairs.** The detector can succeed on cases the oracle retry cannot fix and miss the cases it can. Run the detector’s actual drop-and-retry rule across all questions, including initially correct ones, and report net full-support recall. [Decision rule](/C:/code/qualiusp2026/experiments/exp34_repair_check/check.py:82)
3. **The pooled decision is dominated by a holdout with reused subquestions.** Reconstructing the EXP09 fit split from its seed, I found zero exact question-ID overlaps. But 569 of 937 eligible holdout questions share a fitted subquestion ID, versus 0 of 336 on test. Familiar subquestions could drive a pooled pass. [Training split](/C:/code/qualiusp2026/experiments/exp09_iterative_rerank/train.py:55) · [Split definitions](/C:/code/qualiusp2026/experiments/exp10_adaptive_iterative/PROTOCOL.md:9)
4. **Dropping a passage can change how every remaining pair is tokenized.** An oversized pair can force `longest_first` for the whole batch. Removing it can restore `only_first`, so the first replacement need not be the original runner-up. Spotting uses singleton batches and can also see different text. [EXP34 encoding](/C:/code/qualiusp2026/experiments/exp34_repair_check/check.py:115) · [EXP09 encoding](/C:/code/qualiusp2026/experiments/exp09_iterative_rerank/data.py:86)
5. **The replay check can disagree on ties and still exposes results when it fails.** EXP10 preserves the previous score order when breaking ties. EXP34 starts from paragraph-index order. It also saves and prints the metrics even when agreement falls below 99%, despite the protocol’s instruction to read nothing. [Saved ranking](/C:/code/qualiusp2026/experiments/exp10_adaptive_iterative/rank_scores.py:45) · [Replay](/C:/code/qualiusp2026/experiments/exp34_repair_check/check.py:26) · [Output](/C:/code/qualiusp2026/experiments/exp34_repair_check/check.py:130)
6. **A repair fail can reflect limited opportunity.** The five-point gate is the eligible-case share multiplied by the recovery rate within those cases. It can fail even with perfect recovery if fewer than 5% qualify. The result also covers just one greedy retry after dropping the first wrong pick. [Cases and pass mark](/C:/code/qualiusp2026/experiments/exp34_repair_check/PROTOCOL.md:18)

I inspected the code and split metadata only. No experiment was run and no files were edited.
