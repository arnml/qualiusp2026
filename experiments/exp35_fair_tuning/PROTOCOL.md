# Experiment 35: does the direct rank-16 lead over full fine-tuning survive equal tuning?

Written 2026-12-31, before any run of this experiment, and revised the same day after a Codex pre-run review
([record](../reviews/exp35_prerun_codex.md)). **Not yet run.**

## Question

In the four small models of [exp32](../exp32_direct_lowrank/PROTOCOL.md), the rank-16 change trained directly on the
one-shot selector (**direct16**) scored 1.5 to 7.4 exact-set points above the full model, and 2.4 to 7.1 above full
fine-tuning from the same start (**continued**). direct16 had its learning rate chosen among three; continued used the
recipe rate. Does the lead over continued remain when both have their rate chosen the same way?

## Arms and data

Exp32's code, data and recipe, imported from the pinned commit: the one-shot selector q of each model and seed, then one
epoch of evidence-conditioned pairs.

- **direct16:** rank-16 factors at the rate under trial; biases, normalization and the small matrices at 2e-5, as in exp32.
- **continued:** every weight, from q, at the rate under trial.

Each arm therefore has one tuned number. ELECTRA is not included.

## Rate choice

Ladder: 1e-6, 3e-6, 1e-5, 2e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2.

1. Both arms start with 1e-4, 3e-4, 1e-3; continued also with 2e-5, the recipe rate.
2. The best rate is the one with the most exact sets on the selection questions, seed 0; a tie takes the smaller.
3. Try both ladder neighbours of the best rate. Repeat until both neighbours of the best have been tried, so the choice is
   never at the edge of what was tried. A best rate at an end of the ladder is reported.

A diverged fit (scores that are not finite) can never be chosen. Selection questions: the 200 of exp32's `dev.json`.

## Held-out questions

**1,037 two-support questions of the official MuSiQue-Ans development set** (449 linked groups;
[prepare.py](prepare.py), [heldout.json](heldout.json)). Of its 1,252, those with a supporting passage among any passage
of the fitting or selection questions are dropped, and two with 19 passages. The rest share no subquestion,
(subquestion, answer) pair or supporting passage with those questions, and no model of exp32 has scored them. Earlier
experiments scored many development questions with other selectors, so this is new to these models, not to the project.
The 718 questions of exp31 are not used: the lead was seen on them.

## Measure and pass mark, fixed now

**exact:** both greedy picks are the two supports. **Lead:** direct16 minus continued, mean of three seeds, paired over
questions.

- A model **keeps the lead** if its lead is at least **1.5 points**.
- **Pass:** at least 3 of the 4 models keep it. **Fail:** at least 2 are below it. Otherwise (models not run): not
  established.

Reported, not deciding: the 95% bootstrap interval of each lead over linked groups, each seed, the chosen rates, the
number of rates tried per arm, and, where continued's chosen rate is not 2e-5, the lead of direct16 over continued at
2e-5 on the same questions. That last number separates a change of questions from the effect of tuning.

**Reading.** A pass says tuning the rate does not remove the lead, for this recipe, length and search. It does not make the
method new: it is a low-rank adapter trained directly. A fail says the lead of exp32 cannot be claimed; exp32's registered
tests (within 3 points) are unaffected. The mark is on point estimates: a model can keep the lead with an interval that
includes zero, and that is said when it happens. The intervals hold the three fitted seeds fixed. Either way, one dataset
and two-hop questions.

## Remaining asymmetries

direct16 keeps a second, untuned rate (2e-5) for the parameters trained in full. The search is local: it stops at a
winner whose two neighbours are worse, and does not try the whole ladder. continued may try more rates, which
favors it. One epoch each: a longer training could change both. The rate is chosen on 200 questions and one seed.

## Budget

From exp32 run times on two T4s, simulated: 3.7 to 5.2 h of task time (40 to 54 selection fits), so **about 4 to 6 h of
Kaggle quota** with setup. Deadline 7 h; a task is launched only if it fits. Run after the quota reset of 2027-01-02.
A model without all six runs is "not run".

## Prior before running

Pass: 35%.
