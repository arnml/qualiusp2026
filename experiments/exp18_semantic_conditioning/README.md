# Experiment 18 — Which predecessor helps?

[Protocol](PROTOCOL.md) · [Read-only adversarial review](../reviews/codex_exp18_semantic.md) · [Allocation](manifest.json) · [Pinned Colab notebook](https://colab.research.google.com/github/arnml/qualiusp2026/blob/162efd684a87daeca2d83ed69683012db48ec40f/experiments/exp18_semantic_conditioning/exp18_colab.ipynb)

The study asks whether adding the rank-2 conditioning update makes a cross-encoder more sensitive to the predecessor supplied at the second hop. Both the interaction with the control and the graft's own improvement must have positive lower bounds. A helpful prefix could supply a name without requiring the selector to understand a relation.

## Results on 15 December 2026

**The registered primary passed.** Predecessor sensitivity increased by 39.92 percentage points relative to control (95% paired interval 34.22 to 45.62). Graft sensitivity itself was positive. Both lower bounds exceeded zero. No bootstrap draw for either contrast was nonpositive. Of 491 question-level interactions, 23 were −1, 268 were zero, 181 were +1 and 19 were +2.

| Model | Correct | Same-question | Other-question | Shuffled | Empty | Both supports in two greedy steps |
|---|---:|---:|---:|---:|---:|---:|
| Control | 189 | 187 | 199 | 215 | 347 | 177 |
| Rank-2 graft | 376 | 178 | 197 | 356 | 334 | 363 |
| Full | 410 | 183 | 195 | 385 | 317 | 392 |

The first five columns count questions with the second support ranked first among 18 candidates. The final column counts both supports in either order from all 20, without supplied evidence. Every denominator is 491. All three models used iterative inference for the final column. This comparison cannot establish a benefit over one-shot selection.

| Correct minus comparison | Correct only | Comparison only | Difference in points [95% CI] |
|---|---:|---:|---:|
| Control vs same-question | 86 | 84 | +0.41 [−4.68, 5.50] |
| Graft vs same-question | 214 | 16 | +40.33 [35.44, 45.21] |
| Full vs same-question | 238 | 11 | +46.23 [41.34, 51.12] |
| Graft vs other-question | 199 | 20 | +36.46 [31.36, 41.34] |
| Graft vs shuffled | 41 | 21 | +4.07 [1.02, 7.13] |
| Graft vs empty | 93 | 51 | +8.55 [3.87, 13.24] |

**Conditional preservation remains unresolved.** The full model passed the sensitivity gate. The graft was 5.91 points less sensitive (graft minus full −9.37 to −2.44, 24 wins and 53 losses). This interval excludes zero but crosses the exploratory −3 point margin. We cannot establish non-inferiority or a loss exceeding the margin.

**Interpretation.** Of the 198 net successes for the graft, 42 came from a gain over the empty prefix and 156 from the deficit of the distractor relative to empty. The intact predecessor helped beyond merely tolerating extra text. The shuffled version still led to 356 successes. Surface matching, effects of preserving multiword names and distractor interference remain plausible. Secondary intervals are descriptive and unadjusted. The study covers one fitted pair and a restricted sample with explicit bridges.

[Compact outcomes and model hashes](results/hits.json) · [All intervals, counts and decisions](results/results.json)

## Allocation and matching

The review prompted an alias screen, a near-duplicate screen, a word-order control and explicit comparisons with an empty prefix. The draft target of 512 was reduced to the 491 eligible questions before registration at 66cc047. There was no model scoring during selection. The ordered exclusions below are mutually exclusive. A question that fails an early check is absent from later counts.

| Stage | Removed | Remaining |
|---|---:|---:|
| Two-hop MuSiQue training questions outside earlier manifests | — | 4,879 |
| Structural checks | 4 | 4,875 |
| Shared subquestion with training or a previously selected item | 3,718 | 1,157 |
| Bridge mention checks | 17 | 1,140 |
| Length limits | 479 | 661 |
| No qualifying same-question distractor | 170 | 491 |

Every nonempty prefix matched the correct predecessor in length (mean 90.1 WordPieces). We trimmed 5.6 pieces on average from the same-question negative and 8.1 from the other-question negative. No question, correct passage or candidate required truncation. The same 18 candidates remained for all five conditions.

Normalized first-answer variants occurred in the target on 455 questions and in at least one other remaining candidate on 145. Mean word-set Jaccard overlap with the target was 0.116 for the predecessor and 0.088 for the untrimmed same-question negative. These checks cannot detect every alias. The sample favors explicit bridges and passages that admit length matching. The shuffled prefix retains all tokens but can separate words within names.

## Execution record

The initial notebook (088c6bf) stopped at the tokenizer file checksum. The Drive serialization differed from the local file. The first amendment (b28462a) checked the vocabulary and retained every registered input digest. The second attempt (94bceff) stopped at a missing directory before fitting. The second amendment (5b1e661) created the parent directories and reported progress. Both changes are recorded in the protocol. The amended cell was copied from the committed notebook (162efd6) and checked against its source before execution on the same T4.

The earlier checkpoints could not be verified on the mounted Drive. The registered fallback refitted both models from verified A1 using the exp12 script, seed 0, 18,101 pairs and 4,073 positives each. The T4 ran PyTorch 2.14.1+cu130, Transformers 5.24.1 and NumPy 2.4.6. The full input manifest matched, including all per-question hashes. One GPU allocation warning preceded completion of the first condition. Scoring completed in the same process without changing batches, omitting examples or retrying on outcomes.

The [independent check](check_rankings.py) read the three saved 7 × 491 ranking arrays on Drive. It verified candidate membership, distinct greedy choices and all compact bits. The local archive matched the Colab SHA-256 b6e70c7682426d75b08128bdb325398bfba7ad28d3eb2793123535d496877238 using LF endings. The original arrays and model files stay on Drive in the exp18_5b1e661 directory.

## Name-matching rule, added after the results

[name_rule.py](name_rule.py) picks the candidate that contains the name linking the two hops. This analysis is exploratory. The [output](results/name_rule.json) gives 77.2% for the rule and 76.6% for the graft (difference −0.6 points, 95% CI −5.1 to +3.9). Most items can therefore be solved without the relation. In the 171 items where the rule usually fails, the interval of the graft's gain over an empty prefix includes zero in both strata.

## Reproduction

Run these commands here with uv. The second command exports all 18 binary outcomes and the paired differences for each question in manifest order. The hexadecimal vectors in hits.json concatenate the six conditions in the order correct, same-question, other-question, shuffled, empty, greedy. Bits are packed most significant first with zero padding at the end of each model vector.

    uv run --frozen python analyze.py
    uv run --frozen python paired.py > paired.csv
    uv run --frozen python test_analysis.py

The notebook verifies the model and source hashes. It rebuilds every token sequence from the [pinned training file](https://huggingface.co/datasets/bdsaglam/musique/resolve/22873a405dd809893b22ada0b499299fb612d2df/musique_ans_v1.0_train.jsonl) and matches its digest against the manifest before scoring. It needs A1 on Drive and a free T4. Keep the historical Drive folder intact.

To check the allocation without scoring, run the following from this directory with the training file and A1 tokenizer in their standard locations.

    uv run --frozen python -c "from prepare import *; _, m = prepare(Path('../exp08_musique/data/musique_ans_v1.0_train.jsonl'), Path('../exp04_astra_edit/models/a1/tokenizer.json')); assert m == json.loads(Path('manifest.json').read_bytes())"
