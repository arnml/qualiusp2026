**Hold the run for the encoding fix.** The primary arms use the same checkpoint, ordered questions, and seeds. I found no row-order mismatch in the pinned inputs. `test_code.py` passed with synthetic scorers. No model was run and no files were changed.

1. **BLOCKING — Batch composition can move the primary contrast.** One oversized pair can switch the entire batch to `longest_first`. Adding answers changes the length sort, and greedy removal changes later batches, so even an identical question–paragraph pair can receive different tokens. The synthetic scorer cannot catch this, and disagreement with `e_only_1pass` is only reported. **Fix:** Choose truncation per pair, then pad and batch. Use that encoder for both primary arms. Keep the legacy encoder for exp25 replay only. Add an oversized-neighbor fixture that asserts identical token IDs for a shared pair. [Scorer](/C:/code/qualiusp2026/experiments/exp26_answer_control/exp26_kaggle.py:133) · [Encoder](/C:/code/qualiusp2026/experiments/exp12_matched_control/data.py:81)

2. **BLOCKING for a semantic claim — The empty control leaves several ways to pass.** Separators and extra tokens can change scoring. A correct name can also cue a title or topic, and exact-set scoring gives credit when supports are retrieved out of hop order. **Fix:** Keep the registered gate and label a pass “oracle answer text improves exact-set retrieval.” Add a seeded wrong-answer arm matched on reference slots, token length, and answer type to test whether the correct answer text matters. For a relation claim, also compare gold with distractors matched on answer overlap, on the same oracle-masked hop pools. [Protocol](/C:/code/qualiusp2026/experiments/exp26_answer_control/PROTOCOL.md:36) · [Selection](/C:/code/qualiusp2026/experiments/exp25_oracle_bridge/exp25_kaggle.py:110)

3. **BLOCKING — A failed replay still exposes the contrast.** `analyze()` computes every contrast and the script writes and prints them even when the run is void. Replay also compares hit flags, so different picks can pass with identical flags. **Fix:** Validate seed uniqueness and completeness and check row counts against the allocation. On replay failure, emit only validity diagnostics and skip contrast computation. Save ordered question IDs and per-hop picks for future audits. Describe exp25 replay as outcome parity, since its saved rows contain flags. [Parity and analysis](/C:/code/qualiusp2026/experiments/exp26_answer_control/exp26_kaggle.py:45) · [Output](/C:/code/qualiusp2026/experiments/exp26_answer_control/exp26_kaggle.py:154)

4. **NONBLOCKING — The interval can be sensitive to the grouping universe.** The exp25 review found 186 groups on selected rows and 118 when unselected training rows can connect them. A lower bound just above zero could flip. **Fix:** Report a prespecified sensitivity using full-training-file components mapped back to the same ordered evaluation IDs. Keep the inherited margin and three-way rule. [Exp25 limits](/C:/code/qualiusp2026/experiments/exp25_oracle_bridge/README.md:42)

5. **NONBLOCKING — Kaggle input discovery is fragile.** The first matching A1 mount wins, a missing mount raises `StopIteration`, and the weight hash leaves tokenizer and config drift undetected. The equivalent setup ran in exp25. **Fix:** Require one A1 mount, check its config and tokenizer hashes and all six checkpoint hashes before scoring, and assert one logit per pair. [Kaggle setup](/C:/code/qualiusp2026/experiments/exp26_answer_control/exp26_kaggle.py:95)
---

## Author's handling (2026-12-29, before any scoring)

1. Applied: truncation is chosen pair by pair for all five conditions; exp25's encoding is kept only to reproduce it.
2. Wording applied: a pass reads "the oracle answer text improves exact-set retrieval". The wrong-answer arm and the
   matched distractors were not added: this run is the one missing control, and no relation claim is made.
3. Applied: a void run computes no contrast; seeds and lengths are checked; picks are saved; the comparison with
   exp25 is described as one of outcomes.
4. Applied as a secondary, with no decision.
5. Partly applied: exactly one model mount is required. Config and tokenizer are covered only by the reproduction check.

The margin and the three-way rule stay as inherited from exp25.
