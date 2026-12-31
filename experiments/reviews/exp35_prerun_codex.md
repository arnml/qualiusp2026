# Exp35: pre-run adversarial review (Codex, read-only, 2026-12-31)

Run before any GPU run of the experiment.

## Changes made

1. Fixed: a held-out run now waits until no rate of either arm of its model is still being tried. The analysis also
   requires one rate across seeds.
2. Fixed: held-out questions with a supporting passage among any passage of the fitting or selection questions are
   dropped.
3. Fixed: a diverged rate is scored -1, so it can never be chosen.
4. The analysis now checks the records against heldout.json.
6. Added, descriptive: full fine-tuning at the recipe rate on the same held-out questions.
5, 7, 8. Stated in the protocol (local search, earlier use of the development set, point-estimate mark).

Also found while checking the data locally: two development questions have 19 passages; dropped.

## Review

1. **Held-out scoring can start before rate selection is final.** If `2e-5` leads for `continued`, both `1e-5` and `3e-5` can launch. If `1e-5` wins first and `3e-6` loses while `3e-5` is still running, the scheduler can start held-out jobs. A late `3e-5` win changes the rate for subsequent jobs. The analyzer accepts mixed rates across seeds and reports only seed 0’s rate. [Scheduler](/C:/code/qualiusp2026/experiments/exp35_fair_tuning/exp35_kaggle.py:49), [analyzer](/C:/code/qualiusp2026/experiments/exp35_fair_tuning/analyze.py:34)

2. **Held-out gold passages appear in fitting and selection inputs.** The overlap check compares gold passages on both sides. I found **129 of 1,252** held-out questions with a gold passage that exactly matches a sampled training negative, including the title, and **26** with a gold passage that appears as a selection distractor. Both arms see this overlap, but they can respond differently to the repeated negative labels. [Overlap check](/C:/code/qualiusp2026/experiments/exp35_fair_tuning/prepare.py:20), [negative sampling](/C:/code/qualiusp2026/experiments/exp12_matched_control/train.py:30)

3. **Divergence can eliminate a model or win a tie.** The zero-score fallback handles only scoring assertions that also satisfy a loss or parameter check. A training-time failure or nonfinite logits with finite parameters and low loss can block the architecture. A divergence that does get zero can tie a valid zero-score fit, win on smaller rate, then crash on held-out scoring. [Failure handling](/C:/code/qualiusp2026/experiments/exp35_fair_tuning/exp35_kaggle.py:158), [rate choice](/C:/code/qualiusp2026/experiments/exp35_fair_tuning/exp35_kaggle.py:41)

4. **A rerun can silently combine old and new results.** Output filenames are reused for the same pin. The analyzer checks that record hashes agree with each other, and checks the local held-out manifest only by row count. An old seed file can fill a failed slot, and a reordered manifest of the same size can misassign bootstrap groups. [Output path](/C:/code/qualiusp2026/experiments/exp35_fair_tuning/exp35_kaggle.py:28), [analysis checks](/C:/code/qualiusp2026/experiments/exp35_fair_tuning/analyze.py:24)

5. **A pass leaves a learning-rate explanation open.** `continued` can settle at `1e-4` without trying `1e-5`. The search stops at a local winner on 200 questions from seed 0. `direct16` also keeps a separate stable `2e-5` rate for its full-trained parameters. The pass establishes a lead under these tuning recipes. [Rate search](/C:/code/qualiusp2026/experiments/exp35_fair_tuning/exp35_kaggle.py:22), [optimizer groups](/C:/code/qualiusp2026/experiments/exp32_direct_lowrank/exp32_kaggle.py:147)

6. **A fail cannot isolate the effect of tuning.** Exp35 changes both the rate search and the evaluation cohort. It never evaluates the original exp32 rate choices on the new cohort, so a lost lead could come from the cohort change alone. [Protocol](/C:/code/qualiusp2026/experiments/exp35_fair_tuning/PROTOCOL.md:33)

7. **The held-out cohort has prior experimental exposure.** The manifests overlap with **723** questions scored in exp08 and **354** in exp12. The protocol acknowledges earlier development-set use. These counts limit how strongly a pass can be framed as fresh confirmation. [Earlier scoring](/C:/code/qualiusp2026/experiments/exp08_musique/README.md:3), [exp12 evaluation](/C:/code/qualiusp2026/experiments/exp12_matched_control/PROTOCOL.md:43)

8. **The verdict can be decisive while the estimates are uncertain.** Three point estimates just above 1.5 points pass even if all three intervals include zero. Two just below fail even if their intervals include substantial gains and the other models never finish. The bootstrap also conditions on the three fitted seeds. [Decision rule](/C:/code/qualiusp2026/experiments/exp35_fair_tuning/analyze.py:35)

I inspected the code and checked data and manifest overlap without running the experiment or editing files.
