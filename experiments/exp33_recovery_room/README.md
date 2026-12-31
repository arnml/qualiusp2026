# Experiment 33: room to recover from a wrong first pick

**Result: under the registered mark. The idea, as screened, is dropped.** On the 1,946 deciding questions the room is
**4.6 points** (mark: 5). Rule in [PROTOCOL.md](PROTOCOL.md), committed before counting (e241e12). No GPU. Run
`python count.py` (needs the MuSiQue files of exp08); output in [results.json](results.json). The recall@5 it recomputes
for `b_eval` equals exp14's published 0.8665.

| Set | Questions | Exact set, k picks | All found, k+1 picks | Wrong first | Already rescued | **Room** |
|---|---|---|---|---|---|---|
| **b_eval (decides)** | 1,946 | 69.0 | 80.5 | 6.5 | 1.8 | **4.6** |
| b_tune | 969 | 70.9 | 79.9 | 6.6 | 1.9 | 4.7 |
| b_train | 3,893 | 67.7 | 79.5 | 6.4 | 2.4 | 4.0 |
| dev_fresh | 851 | 57.8 | 70.6 | 10.0 | 2.7 | 7.3 |

Values in percent or points of all questions in the set.

- The margin is small: a binomial 95% interval on b_eval is about 3.7 to 5.6. The dev questions, which are harder, are
  above the mark; they do not decide.
- **What the screen leaves out (noticed on seeing the table, so exploratory).** It counts only a wrong *first* pick.
  About 31% of b_eval questions miss the exact set, and most of them (about 24.5 points) had a correct first pick and
  erred later. Recovery training also acts on those later states, so this result does not show that there is nothing to
  gain there. Testing it needs a new mark, set knowing these numbers.
- One small selector, one seed, 20 candidates: nothing about large pools or long contexts.

## Second look: wrong later picks (not blind)

Registered at 1689013, after the table above had been seen. The result follows from that table by subtraction, so it
describes and confirms nothing. `python count_later.py`, output in [results_later.json](results_later.json).

| b_eval | Questions | Wrong later | Already rescued | **Room** |
|---|---|---|---|---|
| All (2 and 3 supports) | 1,946 | 24.5 | 9.7 | **14.9** |
| 2 supports | 1,505 | 18.4 | 8.3 | **10.1** |
| 3 supports | 441 | 45.4 | 14.3 | **31.1** |

The other sets are similar (15.4, 16.5 and, for the harder dev questions, 22.1 points overall).

**Room is above the 5-point mark, so the screen does not close recovery at later picks.** It does not show that recovery
training would help: these counts cannot separate a pick lost because a wrong passage is in the query from a passage the
selector would miss anyway. That needs the selector run again with the wrong passage removed. For a correct first pick
followed by a wrong second one, recovery training also acts only from the third pick on.
