# Experiment 26: the control exp25 lacks

Registered by the commit of this folder, after a [Codex pre-run review](../reviews/exp26_prerun_codex.md).

Scores one condition before stage 2 of the chain-training pilot. Nothing is trained.

## Question

Exp25 compared Sel-Evidence given the annotated answers (e_bridge) with another checkpoint given the question alone
(q_only). Does e_bridge still recover more exact evidence sets than **the same checkpoint** without the answers?

## Questions, models, conditions

The 1,156 questions and 186 linked groups of [exp25](../exp25_oracle_bridge/README.md), checked against its
`allocation.json`. Sel-Question and Sel-Evidence of exp19, seeds 0 to 2, checked by hash. k is the number of hops.

| Name | Model | After the question | Selection |
|---|---|---|---|
| **e_only** | Sel-Evidence | nothing | k greedy steps |
| e_only_1pass | Sel-Evidence | nothing | one pass, top k |
| e_bridge | Sel-Evidence | answers of the hops it refers to | k greedy steps |
| q_only | Sel-Question | nothing | one pass, top k |
| e_iter | Sel-Evidence | its own earlier picks | k greedy steps |

e_only is e_bridge with the answers removed, procedure unchanged. A pair's score does not depend on earlier picks
when nothing follows the question, so e_only should equal e_only_1pass, the procedure of q_only. The number of
questions where they differ is reported.

**Encoding.** In exp25 one paragraph too long for 512 tokens switched its whole batch to `longest_first`, so a score
could depend on the rest of the batch, which changes with the answers. Here the truncation is chosen pair by pair
(`longest_first` only for paragraphs of more than 508 tokens). All five conditions are scored this way, so their
values can differ from exp25's.

## Validity check, before any contrast

In the same run, three things that exp25 saved are scored again with exp25's encoding and compared with its
`raw.jsonl`, question by question and seed by seed: q_only, e_bridge and the per-hop top-1 of Sel-Evidence without
the answer (`hop.e_only`). This compares outcomes, not picks, which exp25 did not save. If any of the three differs
on more than 0.5% of the questions in any seed, the run is void: no contrast is computed.

## Measure and decision

Primary: exact set, **e_bridge minus e_only**, both from this run, mean of the three seeds, 95% interval from 10,000
bootstrap draws over linked groups (seed 25). The rule and the 3-point margin are those of exp25.

| Result | Decision |
|---|---|
| Gain of at least 3 points and interval above 0 | **the oracle answer text improves exact-set retrieval**: exp25's gate to stage 2 holds |
| Gain of at least 3 points, interval includes 0 | **inconclusive**: the gate is not confirmed |
| Gain below 3 points | **gate withdrawn**: exp25's gain is not shown to come from the answer |

## Secondary (no decision)

- e_iter minus e_only (what the model's own earlier passages add on the same checkpoint), e_bridge minus e_iter,
  e_only minus q_only (the part of exp25's gain due to the checkpoint).
- All by number of hops and per seed.
- The same contrasts with groups linked over the whole training file and then restricted to these questions.

## What was already seen, so this is not blind

Exp25 gave q_only 38.6, e_bridge 47.5, e_iter 50.3 exact set, and top-1 at hops that refer to an earlier one of 47.8
for Sel-Evidence without the answer, 51.3 for q_only and 58.1 for e_bridge. From these the author expects e_only
near or below q_only, and so a primary gain of 8 points or more. The questions were scored in exp25 and some earlier.
This is a control for a gate, not a confirmation.

A pass shows that these selectors use the annotated answer under this oracle setup. It does not separate the relation
from name or topic matching, and says nothing about whether training on whole chains would help.

## Budget

One Kaggle T4, about 1.5 hours (estimated from exp25's 67 minutes).

## How to run

`kaggle kernels push -p .` from this folder. `test_code.py` checks the script without a GPU
(`uv run python test_code.py`).
