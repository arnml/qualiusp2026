# How exp39 will be read

Written on 2027-01-02, after the run was started and before I saw any exp39 score. It changes nothing in PROTOCOL.md:
the marks, the cohorts and the described results stay as registered. Everything under "Exploratory" has no mark.

## Registered reading, in this order
1. Completeness: 30 fits of the three marked arms. A missing one means "incomplete": no mark. Push again with the
   earlier output attached.
2. Validity: not a smoke run; the replayed checkpoint gives exp38's picks; file hashes equal run.json; counts 744 and 1,318.
3. Primary, both groupings: decoy minus hard (at least +3 points, lower limit above 0), decoy minus random (lower limit
   above 0), guard decoy minus random (lower limit above -2 points).
4. Both groupings must give the same decision, otherwise "inconclusive".
5. Write only the sentence the protocol allows for that outcome.
6. Then Holm over the four secondary tests, and the described results, including amendment 2.

**One point to report whatever the outcome.** The table of the protocol lets two rows hold at once: if the guard interval
lies between -2 and 0 points, "supported" and "trade" are both met. The code returns "supported". If that happens, say so
and give the guard number beside the decision.

## Exploratory (needs labels.jsonl of research/iscas/todas)
Of the 744 questions, 245 have a decoy that a model labelled as usable evidence (S).
- A. decoy minus each other arm, on the questions with no S decoy and on those with one.
- B. lenient exact set (an S decoy may stand in for the gold passage of a step it answers): each arm and the contrasts.
- C. share of questions where the iterative selector picks an S decoy, and an N decoy, by arm.

What would change the reading: if the decoy arm gains on the strict score but not on the lenient one, part of the gain is
learning which of two usable passages the annotators marked. If it gains on the questions with no S decoy too, that
explanation does not cover the gain.

Limits: the labels are by a model; the subsets differ in hops and topics; no correction for the number of looks.

## Run it
    python read_exp39.py <folder with raw.jsonl, design.json, run.json, replay.json, results.json> labels.jsonl
    python test_read.py exp38/results/design.json exp38/results/raw.jsonl labels.jsonl     # checks of the script
The script was written from PROTOCOL.md without importing the run's code, after reading it. It prints whether its numbers
and decision equal results.json.
