# Experiment 33: how much room is there to recover from a wrong first pick? (count on saved rankings, no GPU)

Committed before any count. Asked for as a cheap screen before training a retriever with "recover" labels
([research/S2LMR_MAP.md](../../research/S2LMR_MAP.md)).

## Data

The saved `iter_iter` rankings of [exp14](../exp14_benefit_router/README.md): a small MiniLM selector trained by teacher
forcing (M1-iter, one seed), 20 candidate paragraphs per question, MuSiQue train questions never used in exp08 to exp13.
**Deciding set:** `b_eval` (2,000), questions with 2 or 3 supports, so that the first k+1 entries of a ranking are greedy
picks. `b_tune`, `b_train` and `dev_fresh` are reported only.

## Definitions (k = number of supports)

- **wrong first:** the first pick is not a support.
- **already rescued:** wrong first, and all supports are among the first k+1 picks.
- **room:** wrong first and not already rescued. A perfect continuation after that first pick would get all supports
  within k+1 picks, so this is the most that training for recovery could add with one extra pick.

## Rule

**Drop the idea if room is below 5 points** of all deciding questions. The share already rescued is also reported against
5 points; it does not decide, because a low value would not show that there is nothing to gain.

## Limits known in advance

Room is a ceiling, not an expected gain. It is measured on a small selector with 20 candidates and says nothing about
long contexts or large pools. With exactly k picks a wrong first pick can never be rescued: the whole question depends on
allowing an extra pick.

## Second look: wrong later picks (added 2026-12-31, after the first counts were seen)

Committed before `count_later.py` was run, but **not blind**: the result follows by subtraction from the table already in
the README (exact, k+1, wrong first, already rescued). No new mark is chosen for that reason; the 5-point mark is kept.
This look describes; it cannot confirm anything.

Same data and deciding set. **wrong later:** the first pick is a support, and the first k picks are not all supports.
**room later:** wrong later, and not all supports among the first k+1 picks. **already rescued later:** wrong later, and
all supports among the first k+1.

**Reading:** room later below 5 points closes recovery altogether. At 5 or more it only says the screen does not close
it: the count cannot tell a pick lost because of the wrong passage from a passage the selector would miss anyway.
