# Experiment 18 — Does the rank-2 graft use the predecessor?

## Question and prior

Chapter 6, RQ2. Under oracle conditioning on MuSiQue-Ans two-hop dependencies, does the graft increase sensitivity to the correct predecessor relative to a pair-matched control? Expect a positive interaction, possibly entirely explained by entity matching or distractor interference. Neither generic prefix tolerance nor a single model's accuracy establishes chain-following. This is a mechanism diagnostic outside the later locked confirmation family.

## Allocation before scoring

Use the original training release. Exclude every question ID in exp08–15 manifests. Keep exactly two supports, a second decomposition question referring to #1, distinct support indices and 20 passages. Remove examples sharing either decomposition ID with the 1,000 exp12 training questions. Order by SHA256 of 'exp18:' plus question ID. Keep the 491 eligible questions with neither decomposition ID repeated within the test, no tuning. Do not reuse their IDs for confirmation. No model outputs used for eligibility. Publish exact manifest before running.

A1 WordPieces, title then period then text. Keep the full correct predecessor (32–192 tokens), require a literal first answer in it and no first answer in the original question. Choose the shortest non-supporting same-question passage at least as long and at most 20% longer, breaking ties by paragraph index. Exclude either annotated answer and duplicate support titles from this negative. Crop only the negative at the right to the exact prefix length. Exclude examples requiring any further truncation. Remove both predecessor and negative from all five conditions, leaving the same 18 candidates including the second support. Match a different question's passage as an unrelated negative from the selected sample by cyclic search, same length budget and exclusions. Document residual alias and lexical confounding. Also shuffle whole WordPiece groups of the correct passage deterministically, and supply an empty prefix. Keep the internal separator even when empty.

## Models and endpoints

Verify the exp14 pair by committed hashes on Drive. Fallback if unavailable, retrain both once from verified A1 using exp12 registration 975371a, seed 0, 1,000 questions. Never mix. Use exp12 rank 2 per matrix with vector deltas retained. For control, graft and full models, score all candidates in each condition. Highest logit wins, ties by smallest paragraph index. Save question hits. Secondary end-to-end full-support recall@2 uses two greedy selections from all 20 without oracle information under iterative inference for each model.

S is the paired top-1 difference correct minus same-question negative. The primary interaction is S(graft) minus S(control). Require lower two-sided 95% bounds above zero for both interaction and S(graft), otherwise inconclusive or contrary if an upper bound is nonpositive. Use paired percentile bootstrap over questions, 10,000 draws, NumPy default_rng(18), common indices. Report all scores, S for each, graft minus full S and graft correct minus each other control. Conditional on primary success and a positive lower bound for full S, assess preservation only if the lower two-sided 95% bound for graft minus full S exceeds −0.03 (tolerate loss of at most three net next-hop successes per hundred for compression, a pragmatic limit). Secondary diagnostics are descriptive. If correct does not outperform shuffled and unrelated, avoid attributing sensitivity to compositional meaning. With paired SD 0.6, approximate 80% detectable interaction at 491 is 7.6 points. Limited power for preservation. One seed, no cross-family claims.

## Budget

One free Colab T4, at most four GPU hours. No paid API. Stop on unverifiable inputs or incomplete outcomes. No interim decisions, selection on accuracy or outcome-dependent reruns. Save versions, hashes and compact hits. Report nulls, deviations and sensitivity to confounds.

## Decisions after read-only adversarial review and before scoring

The draft targeted 512. Exhausting the ordered pool yielded 491 without relaxing any filters. Freeze all 491. The [review](../reviews/codex_exp18_semantic.md) preceded scoring. No outcomes informed allocation. The study deliberately uses the matched negative from another question as the unrelated-text control. Shuffling supplies a stronger fifth condition with the same tokens.

The executable definition is prepare.py. Exclude overlapping normalized answer spans (case, accents, punctuation, leading English articles and parenthetical variants, including supplied final aliases). Require a normalized bridge match. Screen negative titles against both supports and reject word-set Jaccard at least 0.70 against either support, or against any target-question paragraph for the other-question negative. Use first acceptable non-support by cyclic question order then index. These are proxies, not exhaustive entity resolution. Report bridge matches in the target and other candidates, right cropping and mean untrimmed lexical overlap with the target. The manifest gives question, predecessor, target, distractor, prefix length, donor ID and index, then a hash of all token inputs.

Group continuation pieces with their word. Permute groups, including punctuation and title, by sorting SHA256 of 'shuffle:<question ID>:<zero-based group index>'. No multiword span protection. Format [CLS] question [SEP] prefix [SEP] candidate [SEP] with segment 1 only on candidate and last separator. No 512-token overflow even with the two longest passages. For the two-step diagnostic omit the internal separator at step one, then supply the entire selected passage at step two, excluding it from consideration. Success requires both distinct supports in either order.

Report paired discordances, bootstrap intervals, sign distribution of the interaction, and correct versus empty and shuffled. Zero lower bounds fail positivity. A nonpositive upper bound counts as contrary. Conditional preservation is exploratory. A positive interaction without a benefit over empty is compatible with reduced interference. An interval containing zero for correct minus shuffled cannot establish equivalence. The negative conditions can still differ in topic and lexical overlap. No causal conclusion about general reasoning follows from this design.

## Execution amendment 1, before any scoring

Notebook 088c6bf stopped on the byte hash of the Drive tokenizer before downloading MuSiQue or loading the evaluation models. A1 weights matched. Keep the registered input sequences fixed. Require the same sorted 30,522-entry vocabulary digest and the exact registered hashes of all questions, all 20 passages per question and all five prefixes, plus the complete manifest comparison before scoring. Record the actual tokenizer file digest in output. If these inputs differ, stop. This permits serialization differences only insofar as the actual scored inputs stay identical. No change to examples, model selection, endpoints, decision rule or bootstrap.

## Execution amendment 2, before fitting or scoring

Notebook 94bceff verified the vocabulary and dataset, selected the registered refit branch, then stopped creating the nested input folder. Create the missing parent directories, reuse only the byte-verified training file and display subprocess progress. The registration and analysis are unchanged.
