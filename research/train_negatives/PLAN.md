# Are the negatives that exp39 inserts usable evidence? (exploratory)

Written on 2027-01-02, before any of these passages was labelled and before I saw any exp39 score. It changes nothing in
exp39: no mark, no code, no arm.

Exp39's decoy arm puts decoys in 626 negative places; the hard arm puts other passages in the same places. Both sets
(1,252 pairs, training questions) are labelled by a language model with the rubric of research/iscas/todas/PLAN.md
(S, U, N, and for S the steps answered). The rater does not see which arm a passage came from, and the pairs are shuffled.

Reported, per arm: share of S and U; and share of S that answers the step being trained or a later one, which is the case
where the label "negative" is wrong (the earlier steps are already covered by the passages in the query).
A second rater labels 150 pairs drawn with seed 20270102; equal labels and kappa are reported.

Reading: a clearly higher share of wrong negatives in the decoy arm means the arm was also taught to reject usable
evidence, which would count against its gain or explain its lack of one. Labels are by a model, not by people.
