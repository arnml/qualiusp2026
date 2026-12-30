**Hold the full Kaggle run.** The current screen can advance a residual that adds little evidence value or reject one because its training signal is weak. I checked the code and split metadata against the SHA-matched local MuSiQue file. No models were run and no files were modified.

1. **BLOCKING — Different first picks and training budgets confound the decision.** Residual and rule use the frozen scorer at hop 1. Concat can lose there through fine-tuning drift or win through domain adaptation before any evidence is read. Filtering examples before batching also changes the optimizer schedule across arms, including the penalty ablation. **Fix:** use the same frozen first pick for every arm in the decision, report ordinary concat separately, and build matched later-hop batches with the same right examples, update count, and LR schedule. Mask the wrong loss in the no-penalty arm while keeping its right-loss normalization identical. [Scoring and arm setup](C:/code/qualiusp2026/experiments/exp27_null_residual/exp27_kaggle.py:311) · [Training loop](C:/code/qualiusp2026/experiments/exp27_null_residual/exp27_kaggle.py:262)

2. **BLOCKING — The training target and diagnostic disagree.** BCE rewards every remaining support, but `one_step` counts only `chain[t]`. A scorer can improve according to its training target and lose the `wrong` gate by picking another valid support. Also, same-question wrong prefixes are sampled independently of candidate negatives, so a passage can appear on both sides during training. Evaluation always excludes those passages. **Fix:** use any-remaining-support top-1 for the decision, retain strict next-hop top-1 as a diagnostic, and draw the shared right/wrong candidates only after excluding both prefixes. Add tests for a later valid support and a prefix–candidate collision. [Example construction](C:/code/qualiusp2026/experiments/exp27_null_residual/exp27_kaggle.py:69) · [Diagnostic](C:/code/qualiusp2026/experiments/exp27_null_residual/exp27_kaggle.py:116)

3. **BLOCKING — Saturation can starve the residual, and a pass need not show the penalty helped.** With zero initial delta, the right-prefix gradient is `sigmoid(s_Q) − y`. Confident, correct frozen logits contribute little while the wrong-prefix penalty suppresses corrections. Conversely, residual can beat both concats on `wrong` by falling back to `q_only`, even if the no-penalty residual is equally good. **Fix:** pre-register a training-only check of frozen margins and initial right-loss gradients, by hop and overlap with exp19 fit atoms. If the signal is saturated, calibrate the frozen-logit scale on tuning data before the screen. Require improvement over the matched no-penalty arm on the metric used to credit the penalty, and report `residual − q_only` on `wrong`. [Loss](C:/code/qualiusp2026/experiments/exp27_null_residual/exp27_kaggle.py:274) · [Decision rule](C:/code/qualiusp2026/experiments/exp27_null_residual/PROTOCOL.md:46)

4. **BLOCKING — The allocation violates the protocol’s prior-use exclusion.** The selected train/tune splits include 50/6 exp20 IDs and 196/34 exp21 IDs. Also, 165 of 200 tuning rows share a subquestion with the new training set, and all tuning rows are two-hop while evaluation is three- and four-hop. That can miscalibrate the rule in either direction. **Fix:** explicitly exclude exp20 `natural.json` and exp21 `allocation.json["test"]`, then reserve an atom-disjoint tuning set with three- and four-hop coverage before filling the training quota. Include `beta=0`, break ties toward smaller beta, and freeze the regenerated IDs before scoring. [Split](C:/code/qualiusp2026/experiments/exp27_null_residual/exp27_kaggle.py:40) · [Rule tuning](C:/code/qualiusp2026/experiments/exp27_null_residual/exp27_kaggle.py:323)

5. **NONBLOCKING — The smoke path can miss encoding failures and emits a decision.** Training uses batch-wide fallback, while scoring uses a hard-coded per-pair cutoff. An oversized training candidate can change truncation for unrelated pairs in its batch. Donor lookup also raises `StopIteration` if a revised split has a lone row reaching a hop. **Fix:** share one per-pair encoder with tokenizer-derived limits and a reserved query token, choose donors only for donor cases with an explicit empty-pool fallback, and make smoke mode exit before metrics and decision output. Exercise the boundary lengths and lone-donor case with synthetic tests. [Training encoder](C:/code/qualiusp2026/experiments/exp12_matched_control/data.py:86) · [Scoring encoder](C:/code/qualiusp2026/experiments/exp27_null_residual/exp27_kaggle.py:236) · [Smoke output path](C:/code/qualiusp2026/experiments/exp27_null_residual/exp27_kaggle.py:343)
---

## Author's handling (2026-12-30, before any result was read)

1. Applied: one frozen first pick for all systems; the four trained arms share items, order and update count.
2. Applied: the decision counts any remaining support (strict version reported); candidates exclude both prefixes.
3. Partly applied: a win on wrong prefixes counts only if residual also beats residual_nopenalty there; the log reports
   the frozen error on training items. No rescaling of the frozen logit.
4. Applied: exp20 and exp21 questions excluded; tuning set disjoint in subquestions from training, with 3 and 4 hops,
   beta 0 included.
5. Applied: one per-pair encoder; lone-donor fallback; the smoke run exits before any metric is analysed.

---

## Author's handling (2026-12-30, before any result was read)

1. Applied: one frozen first pick for all systems; the four trained arms share items, order and update count.
2. Applied: the decision counts any remaining support (strict version reported); candidates exclude both prefixes.
3. Partly applied: a win on wrong prefixes counts only if residual also beats residual_nopenalty there; the log reports
   the frozen error on training items. No rescaling of the frozen logit.
4. Applied: exp20 and exp21 questions excluded; tuning set disjoint in subquestions from training, with 3 and 4 hops,
   beta 0 included.
5. Applied: one per-pair encoder; lone-donor fallback; the smoke run exits before any metric is analysed.
