# Decoy labels and a recount of exp38 (exploratory)

Written before any decoy outside the sample of 50 was labelled. It changes no registered mark of exp38 or exp39.
Everything it reports is exploratory. The labels are made by a language model, not by people.

## What is labelled
Every (question, decoy) pair of the 744 questions of exp38 (2000 pairs). The rater sees the question, its annotated
sub-questions with answers, and the decoy passage. It does not see which decoys any selector picked.

- S: the passage alone states a fact that answers one of the sub-questions or the final question, so choosing it in place
  of a gold passage would not clearly be wrong. The rater also names the step or steps it answers.
- U: part of a needed fact, needs a real inference, or the annotated step is itself wrong or unclear.
- N: none of those facts, even with the same topic or name.

## Agreement, reported with the results
- A second, independent model rater labels 200 pairs drawn with seed 20270101: share of equal labels and Cohen's kappa.
- The two readings of the sample of 50 (11 S and 10 S; 44 of 50 equal) were made before this plan.
- Any labels the author gives by hand are reported beside them.

## Recount, on the saved picks of exp38 (no model is run)
Same statistics as exp38: iterative selector, exact set, mismatched minus matched names, mean of three seeds, 10,000
bootstrap draws over linked groups (seed 38), with both groupings.
1. All 744 questions (must reproduce exp38's numbers exactly).
2. Questions with no S decoy.
3. Questions with no S and no U decoy.
4. Questions with at least one S decoy.
For each: the contrast, renamed decoys minus original, iterative minus first step, first step and one shot, how often a
decoy is picked, the number of questions by hops.
5. Lenient exact set, original names only: a pick set also counts when an S decoy stands in for the gold passage of a
step it answers. Iterative, first step and one shot, strict beside lenient.

## Reading it
No threshold and no decision. The subsets are chosen by what the decoys say, so they differ in hops and topics, and the
comparison between subsets is not causal.
