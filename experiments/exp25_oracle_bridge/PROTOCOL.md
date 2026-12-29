# Experiment 25: how much can an ideal bridge add? (draft, not registered until committed)

Stage 1 of the pilot on whole-chain training. Nothing is trained.

## Question

With the current selectors, does giving each hop the annotated answer of the hop it depends on recover more exact
evidence sets than the question alone?

## Questions

MuSiQue training file (pinned), 3 and 4 hops, 20 paragraphs and distinct supports, no subquestion shared with the
1,000 fitted questions, not in any exp13 set nor in the exp19 test set. At most 1,156 questions (counted from the
ids; the two paragraph filters are checked at run time). Groups are questions linked by shared subquestions.

Some of these questions were scored before (exp19 reserve used by exp20 and exp21, and sets of exp14). This stage
is a gate, not a confirmation: nothing is fitted or tuned on them.

## Models and conditions

Sel-Question and Sel-Evidence of exp19, seeds 0 to 2, checked by hash. k is the annotated number of hops.

| Name | Model | What follows the question at each step | Selection |
|---|---|---|---|
| q_only | Sel-Question | nothing | one pass, top k |
| q_bridge | Sel-Question | answers of the hops it refers to | k greedy steps |
| e_bridge | Sel-Evidence | answers of the hops it refers to | k greedy steps |
| e_gold | Sel-Evidence | the gold passages of the earlier hops | k greedy steps |
| e_iter | Sel-Evidence | its own earlier picks | k greedy steps |

"Refers to" means the `#1`, `#2` marks in the annotated subquestion. The last answer is never used.

## Measure and decision

Primary: exact set (the k picks are the k supports), e_bridge minus q_only, mean of the three seeds, 95% interval
from 10,000 bootstrap draws over linked groups (seed 25).

| Result | Decision |
|---|---|
| Gain of at least 3 points and interval above 0 | go on to stage 2 |
| Gain of at least 3 points, interval includes 0 | inconclusive |
| Gain below 3 points | stop |

The 3 points are the margin of the pilot protocol. **This three-way rule is a proposal; change it before running,
not after.**

## Secondary (no decision)

- The other contrasts, by number of hops, and per seed.
- Top-1 at every hop that refers to an earlier one, with the earlier supports removed from the candidates.
- The spread and intraclass correlation of the paired difference on these groups, and the smallest effect the
  pilot could detect if its arms differed as much as these two do.

## How to read a failure

These selectors never saw a bare answer after the question in training. On the exp19 questions, at the last hop,
answers in place of the earlier passages gave Sel-Evidence 74.8 (2 hops) and 70.4 (3 hops), against 71.0 and 63.6
with the question alone and 79.6 and 75.4 with the passages (from exp19 `results/raw.jsonl`, computed on
2026-12-29, not a registered contrast). A stop here can mean that the current models cannot use a bare answer,
not that a trained link selector could not. e_gold separates the two only in part.

## Still to do before running

- Adversarial review, as AGENTS.md asks.
- Commit this folder, which registers the rules.

## Budget

One Kaggle T4. Estimated 1 to 2 hours (not measured).

## How to run

With the Kaggle CLI, from this folder: `kaggle kernels push -p .`

In the website instead: new notebook, paste `exp25_kaggle.py` in one cell, add the dataset
`arnmoya/exp21-selector-models`, choose accelerator GPU T4, turn internet on, then Save Version and Run All.

Send back `results.json` and `run.json`, or the line that starts with `DECISION` and what is printed above it.

## What was tested without a GPU

The whole script ran on synthetic rows built from the repository's saved ids, with stand-ins for torch and the
models: the selection gives 1,156 questions (1,040 of 3 hops, 116 of 4) in 186 groups, and the selection,
decision and bootstrap checks pass. It has not run with the real models or the real MuSiQue file.
