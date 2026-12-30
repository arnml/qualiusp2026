# Experiment 29. Can a fixed-rank graft keep more of the benefit of evidence?

Exploratory screen on reused MuSiQue questions. Experiment 28 is left available for the parallel score-contrast proposal. The [prior work note](../../research/FUNCTIONAL_SELECTION.md) describes related selection methods. We test the choice of calibration objective. No priority claim.

## Design fixed before evaluation

Use the three matched question-only and evidence checkpoint pairs of exp19 (seeds 0, 1, 2). Verify their hashes. Select directions separately per seed with the same examples. No new fit of the encoder.

- Evaluation uses the entire ordered exp21 test list (870 questions). Link shared subquestions transitively across the full training file as in exp26. Exclude all 237 evaluation groups from calibration. Take the first 64 remaining exp19 test questions per hop count (2, 3) by SHA-256 of "exp29:" plus ID, giving equal calibration weight to the harder three-hop stratum. The [allocation](allocation.json) fixes both lists and evaluation groups. Abort on any mismatch. These sets were chosen with earlier results known. Leave the reserve alone.
- Predict the final support. For each question use three inputs, the correct earlier passages, the same number of distractors drawn without replacement from that question, or the question alone. Order distractors by SHA-256 of "exp29:" plus ID, colon and zero-based paragraph position. Exclude both prefixes from the candidate pool in all conditions. This changes the exp21 task, so rescore the comparators. Use exp12 text order and pairwise truncation as in exp26. Ties go to the smaller paragraph position.
- Only the ranking of the last support is measured. These controlled prefixes cannot establish utility with the model's own earlier picks. They also cannot distinguish name matching from use of a relation.

## Method

For each matrix of the matched difference (evidence minus question-only), take a thin SVD once on CPU in float32. Keep vectors and matrices of minimum dimension at most two in full as in exp21. The rank budget is per remaining matrix. Keep the leading half of the budget (one component at rank 2, two at rank 4). Call the resulting model the anchor. Alternatives for the remaining slots are the next components up through 16, including those of ordinary truncation.

At the anchor in eval mode compute, for each input condition, the gradient G of the mean cross-entropy over candidates (one target per question, raw scalar logits). The first-order predicted decrease in loss from adding direction i of a matrix is g_i = −σ_i u_iᵀ G v_i. Use the following score for functional selection, with no tuning.

    g_correct - 0.5 max(0, -g_wrong) - 0.5 max(0, -g_empty)

Within each matrix retain the highest scores, breaking ties by earlier singular index. Add the original components without rescaling. This approximation can fail when components interact or when the wrong prefix is informative. The penalties protect performance on average in the linear approximation. They give no guarantee per question.

Comparators at each rank use the same anchor and slots. SVD takes the next leading components. Correct-only uses g_correct. Random samples slots uniformly without replacement in sorted matrix order with NumPy default_rng(2900 + 10 * seed + rank), one draw per seed as a diagnostic. Record indices, gradient scores, and parameter counts. Also score the original question-only and evidence checkpoints for context. A comparison with direct LoRA training is deferred until the screen warrants another fit.

## Decision

Rank 2 is primary. Top-1 accuracy differences in fractions, functional minus SVD, averaged over three seeds then questions. Use paired percentile 95% intervals over 10,000 resamples of the 237 whole-file groups with replacement (NumPy default_rng(29), weight all questions equally within a resample). Seeds are fixed. A gain of .03 would recover about half the earlier rank-2 deficit on exp21. The tolerable loss is .03 per safeguard.

- Advance if the correct-prefix gain is at least .03, its lower limit exceeds zero, all three seed gains are positive, and lower limits for wrong and empty exceed −.03.
- Stop for this design if the upper limit on correct is below .03, or the upper limit for either safeguard is below −.03.
- Otherwise inconclusive. No decision from rank 4 or random. Report all conditions for each arm, paired differences against SVD and correct-only, per seed, and the number of matrices with different choices. An advance only supports a follow-up against SVD. Credit for the penalties requires separate evidence against correct-only.

No correction for the exploratory comparisons. Earlier scores informed the margins. The paired discordance is unknown. Even 237 equally weighted independent groups with 10% discordance would give a rough 95% half-width of 4.0 points. A small effect may remain unresolved.

## Diagnostics fixed after [review](../reviews/exp29_prerun_codex.md)

Report arm accuracies by hop, new full-minus-SVD deficit, benefit above the original question-only model's empty accuracy, and the functional-minus-SVD gain on correct minus that gain on wrong and on empty. Require positive lower bounds for both interactions to describe a gain as evidence-specific. Report discordance and group sizes. Report retained matrix energy and overlap of selected slots. At rank 2 include SVD with the added component scaled per matrix to match the functional addition's norm (anchor intact). Retain the penalties for follow-up only if functional beats correct-only with a positive lower bound on at least one condition and lower bounds above −.03 on the other two. These diagnostics cannot change the primary resource decision.

## Budget and priors

One free Colab T4, one session at a time, after exp27 releases its GPU. Allow up to six GPU hours total, with resume by completed arm. Report incomplete runs as such. No early decision from partial seeds. Use the existing pinned data file, a generated notebook pinned to the reviewed commit, and record software versions. Local tests use synthetic scores and tensors plus split metadata only.

Subjective priors before scoring are 15% advance, 45% stop, 40% inconclusive. The leading directions may already be near optimal, and derivatives at the anchor may fail to predict joint additions.
