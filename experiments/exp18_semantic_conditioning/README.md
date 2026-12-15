# Experiment 18 — Which predecessor helps?

[Protocol](PROTOCOL.md) · [Read-only adversarial review](../reviews/codex_exp18_semantic.md) · [Allocation](manifest.json) · [Pinned Colab notebook](https://colab.research.google.com/github/arnml/qualiusp2026/blob/162efd684a87daeca2d83ed69683012db48ec40f/experiments/exp18_semantic_conditioning/exp18_colab.ipynb)

The study asks whether adding the rank-2 conditioning update makes a cross-encoder more sensitive to the predecessor supplied at the second hop. Both the interaction with the control and the graft's own improvement must have positive lower bounds. A helpful prefix could supply a name without requiring the selector to understand a relation.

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

## Reproduction

Run these commands here with uv. The second command exports all 18 binary outcomes and the paired differences for each question in manifest order. The hexadecimal vectors in hits.json concatenate the six conditions in the order correct, same-question, other-question, shuffled, empty, greedy. Bits are packed most significant first with zero padding at the end of each model vector.

    uv run --frozen python analyze.py
    uv run --frozen python paired.py > paired.csv
    uv run --frozen python test_analysis.py

The notebook verifies the model and source hashes. It rebuilds every token sequence from the [pinned training file](https://huggingface.co/datasets/bdsaglam/musique/resolve/22873a405dd809893b22ada0b499299fb612d2df/musique_ans_v1.0_train.jsonl) and matches its digest against the manifest before scoring. It needs A1 on Drive and a free T4. Keep the historical Drive folder intact.

To check the allocation without scoring, run the following from this directory with the training file and A1 tokenizer in their standard locations.

    uv run --frozen python -c "from prepare import *; _, m = prepare(Path('../exp08_musique/data/musique_ans_v1.0_train.jsonl'), Path('../exp04_astra_edit/models/a1/tokenizer.json')); assert m == json.loads(Path('manifest.json').read_bytes())"
