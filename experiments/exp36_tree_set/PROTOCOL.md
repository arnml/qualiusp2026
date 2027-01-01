# Experiment 36: does scoring evidence sets as trees hanging from the question help?

**On hold since 2027-01-01: do not run as a screen.** It would score the only questions left for a confirmation (see
`research/tese_2027_01/`). Experiment 37 comes first.

**DRAFT, written 2027-01-01. Not registered until committed. Nothing has run on a GPU.** AGENTS.md asks for an
adversarial review (recorded in `experiments/reviews/`) and a commit of this folder before running. Every mark below can
still be changed by the author until that commit, not after it.

This is a screen on training-file questions. It never reads the official development file, and a pass is a reason to
register a confirmation, not a result for the thesis by itself.

## Question

If each candidate is encoded once with the question, does a model over whole sets, which adds up every way of linking
the passages in a tree that starts at the question, select exact evidence sets (a) about as well as the iterative
selector, which re-encodes at every step, and (b) better than the same encoder without that structure?

## Model

Each of the 20 candidates is encoded once with the question by the MiniLM-L6 cross-encoder, starting from A1 and trained
end to end. `cls_j` is its summary vector (A1's pooled output). From these cached encodings only:

- root potential `r_j = exp(w . cls_j + w0)`, starting at A1's own head;
- directed link `A_ij = exp(g(i,j) + c . cls_j + c0)`, parent i, child j, with
  `g(i,j) = a (MaxSim(i,j) - 1) + cls_i^T U V^T cls_j`. MaxSim is the mean, over the passage tokens of i, of the largest
  cosine with a passage token of j, after a projection to 64 dimensions. Question tokens are excluded. U, V have rank 16.

For a set S: `L_jj = r_j + sum_{i in S, i != j} A_ij`, `L_ij = -A_ij`, score(S) = log det L(S). By the Matrix-Tree theorem
the determinant is the sum, over all trees that hang from the question and span S, of the product of their potentials.
P(S) = exp(score(S)) normalised over **all** sets of the same size (at most 4,845), exactly. Loss = -log P(gold set), with
k = the number of annotated supports. The order of the hops is never used.

Computation: the determinant is obtained by eliminating one passage at a time in log space. It is the same number as
`slogdet`, but only adds positive terms, so it does not lose precision when potentials differ by many orders of magnitude.

## Arms: same encoder, recipe, questions, seeds (0, 1, 2), order of questions and epochs

| Arm | Score of a set | Difference from tree |
|---|---|---|
| **tree** | log det L(S) | |
| nocycle | sum over j in S of log(r_j + sum of A_ij over i in S) | same potentials, each passage takes its own parent, cycles allowed: no determinant |
| pairsum | sum of log r_j plus, for each pair, (log A_ij + log A_ji)/2 | no direction, no root, every pair counts |
| unary | sum of log r_j | no links: one-shot selection trained with the set likelihood |
| chain | P(S) = sum over orders of products of step probabilities, score(j given picked) = log(r_j + sum of A_ij over picked), softmax over what is left | normalised at every step, as an iterative selector |

All are decoded exactly: all sets are scored; for chain, dynamic programming over subsets sums over the orders. In
pairsum, c and c0 start at 0, because no root competes with its links; in the others they start at w and w0.

Comparators, not trained here, from exp19 (1,000 questions, seeds 0 to 2, checked by hash), scored on the same questions
with exp25's retrieval code and exp26's pair-by-pair truncation:

- **Sel-Evidence iterative:** greedy, its own earlier picks after the question, k steps. 39, 57 or 74 passes per question
  of 2, 3 or 4 hops, against 20 for the arms above.
- Sel-Question one shot: top k.

## Training

The 1,000 fitted questions of exp12. Exp12's recipe: AdamW, 2e-5, weight decay 0.01, 10% warm-up, linear decay, clipping
at 1.0, 32 bits. **One epoch**; 1 question (20 pairs) per step, 1,000 steps. The projection, U, V and the scale a are new and
use 1e-3. No rate was tuned, for any arm.

## Evaluation questions

MuSiQue training file (pinned), 20 paragraphs, distinct supports, no subquestion shared with the fitted questions, not in
any exp13 set nor in the exp19 test set.

- The 1,156 questions of 3 and 4 hops of exp25 (checked against its `allocation.json`).
- **1,156 two-hop questions** added by whole linked groups: only groups with no 3 or 4 hop question and at most 10
  members, in a fixed hash order. Small groups give more independent evidence for the same number of questions, and leave
  out the topics with many near-duplicates.

Groups are questions linked by shared subquestions over everything eligible. Other selectors scored many of these questions
in earlier experiments; no arm of this one was fitted or tuned on them. Questions with a support passage that also appears
among the passages of a fitted question are flagged and left out in a sensitivity analysis.

## Measure and tests, fixed now

**Exact set with k given**, mean of three seeds, all 2,312 questions together. For each contrast: paired difference, 95%
interval from 10,000 bootstrap draws over linked groups (seed 36), and a sign-flip test of whole groups (100,000 draws).
**Holm over the five contrasts:** tree minus Sel-Evidence iterative (one-sided, against -3 points), tree minus pairsum,
tree minus chain, tree minus nocycle, tree minus unary (two-sided).

| | Contrast | Mark |
|---|---|---|
| **H1** | tree - Sel-Evidence iterative | not inferior: lower 95% limit above **-3 points** |
| **H2** | tree - pairsum, and tree - chain | each: Holm p below 0.05 and at least **2 points** |
| **H3** | tree - nocycle | Holm p below 0.05 and at least **2 points**. If it fails, no claim about trees is made; the method is reported as attachment scoring over whole sets |
| **Kill** | tree - unary | below **5 points** (mean): stop the direction, whatever H1 and H2 say |

Decision: **stop** if the kill rule applies; **go on** if H1 and both parts of H2 pass; otherwise **not established**,
naming the marks that failed. H1 is decided by its interval; its p value only takes a place in the Holm family.

**Validity of H1.** On the 1,156 questions of exp25 the two comparators must give the same outcome as the rows saved by
exp26 on all but 0.5% of the questions, for every seed. If not, H1 is void and the rest stands.

## Secondary (no decision)

- **k chosen by the model:** the best of all sets of 2 to 4 passages by score plus a bias for its size. The biases are
  fitted afterwards on the fitted questions, by maximum likelihood of the annotated size. The loss never compares sizes,
  so a weak result here says little about a model trained to choose k.
- By number of hops and per seed; the other contrasts among arms and comparators; log P(gold).
- Main contrasts with seeds resampled too, with groups linked over the whole training file, and without the flagged questions.

## What this can and cannot detect (approximate)

From the spread of earlier contrasts (exp26, 3 and 4 hops; exp31, two hops, same MiniLM), a contrast as noisy as iterative
minus one shot would have a standard error near 1.6 points here. Then H1 passes only about half of the time if tree and the
iterative selector are truly equal, and about 9 times in 10 if tree is 2 points better. Arms that share the encoder should differ
less; with a standard error of 1.1, a true gain of 2 points passes H2 about one time in four, and about 3.7 points are needed for
80%. **So "not established" is a likely outcome even for a small real gain, and is not evidence of no gain.** The intervals
hold the three seeds and the 1,000 training questions fixed.

## The case for the null, to be put to the reviewer

- On lexical features only (exploratory, 577 MuSiQue questions, k given), the local chain did at least as well as the tree
  (32.1 against 28.6, difference not significant), while the tree beat nocycle by 7.5 points. On HotpotQA and 2Wiki nocycle
  matched the tree. So H2 against chain and H3 may well fail.
- Tree minus chain changes two things: normalisation at every step, and how many orders of each tree are counted.
- Unary lacks the three new matrices: tree minus unary includes their capacity and their own learning rate.
- Two-hop sets have only three trees; the gain, if any, may come from 3 and 4 hops alone.
- A mean over about 100 tokens may drown the few that name the linking entity. A failure may be of this link, not of trees.
- The exp19 comparators had 1,132 steps of 16 pairs, the arms have 1,000 of 20 (one question each).
- A gain over pairsum may come from the non-linear sum (the best tree dominates), not from direction or root.

## Budget

One Kaggle T4, **estimated 2.5 to 3.5 hours, not measured**: about 1.75 million passes (478,000 comparators, 300,000 training,
975,000 evaluation), at the repository's measured 60 to 104 pairs per second trained and 350 to 500 scored, plus an
assumed minute or so per fit for MaxSim and set scoring. Start, end, GPU, passes and script hash are saved in `run.json`.

## How to run (after review and commit)

1. Smoke, about 10 minutes (estimate): in a copy, set `SMOKE = True`, change the kernel id, push. It runs every arm on a few
   questions with one seed and gives no decision. Do not read its scores.
2. `kaggle kernels push -p .` from this folder.
3. `python exp36_kaggle.py --analyze <downloaded folder>` recomputes `results.json` from the saved files with numpy only.

Flags for later experiments, not for this run: `--epochs`, `--step-questions`, `--micro-questions`, `--amp`.

Saved: `allocation.json`, `raw.jsonl` (picks, best set of each size, normalisers, log P(gold), loss curve, per model and seed),
`potentials_*.npz` (all root and link potentials, so other decodings need no GPU), `models/`, `parity.json`, `run.json`.

`python3 -B test_code.py` checks the script without a GPU (the torch part is skipped if torch is not installed).

## What was tested without a GPU (2027-01-01)

On a CPU with torch 2.16 and transformers 5.24.1: the determinant against enumeration of all rooted trees (1 to 4 passages) and
`slogdet`; the chain against enumeration of all orders; gradients against finite differences; the selection on the ids saved in the
repository (1,156 + 1,156 questions, 642 groups); the tests and decisions on synthetic outcomes; and the whole script, full size, on
invented text with tiny random models. The invented text has planted links and the arms with links learn them, which checks
the code, not the idea. **Not tested:** a real GPU, Kaggle, the real A1 and exp19 weights, the real MuSiQue text, speed, memory, `--amp`.
The real file holds more two-hop questions than the repository's ids, so the number of groups will differ.
