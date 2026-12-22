# Experiment 19: format, name or relation? (registered before any fit or score)

## Why

Recovery of the iterative recall gap (exp12, exp16, exp17) cannot tell use of evidence from tolerance to a longer input. A selector that ignored the prefix would score like the question-only control in one-shot mode. That alone "recovers" 88.2% on MuSiQue, 102% on 2WikiMultiHopQA and 94.2% in exp17, against 86.8%, 97.1% and 89.5% for the rank-2 update. Exp18 showed sensitivity to content, but matching the bridge name could explain it. We separate three explanations.

1. **Format.** The selector learned to accept a longer query with separators.
2. **Name.** It links the prefix to a candidate through a shared entity.
3. **Relation.** It uses which entity holds the role the question asks for.

## Selectors

All start at the HotpotQA selector (A1), exp12 recipe, the same 18,101 (passage, label) pairs in the same order, 1,000 MuSiQue questions, one epoch, seeds 0, 1 and 2, all refitted in one Colab environment.

| Name | Query during training |
|---|---|
| Question-only control (M1-ctrl) | question |
| Evidence-conditioned selector (M1-iter) | question + annotated passages of the earlier steps |
| **Mismatched-evidence control** | question + the earlier-step passages of another training question |

The mismatched prefixes are a permutation of the correct ones within each step (`donors.json`), so their distribution, wording, length and format are identical and only the pairing with the question is broken. The permutation minimizes squared length differences (mean gap 0.9 tokens of 104 at step 1). Donor passages do not occur in the receiver's pool or contain the normalized title of a remaining support. Other aliases are not detected; `donors.json` reports how often the linking name occurs in correct and in mismatched prefixes. For each seed we also build the rank-2 update (exp12 method) and the vectors-only update (bias and normalization changes alone).

## Data

`prepare.py` used question metadata only. From MuSiQue training questions unused in exp08–18 we dropped those sharing a subquestion with the 1,000 fitting questions. Linked questions (shared subquestions) stay together. Groups above five go to the reserve. A hash order fills 300 two-hop questions, and all remaining eligible three-hop questions in small groups (226). **Test: 526 questions in 249 groups.** Everything else, including all 29 eligible four-hop questions, is reserved for the later confirmation and is not scored here.

`roles.py` builds 960 role-reversal items (24 relation families × 20 name draws × 2 wordings of the question). Each item names two invented people in four prefixes, crossing who holds the asked role with who is mentioned first. All four contain exactly the same words. The two candidate biographies never change. The selector must score the right one higher. A scorer using only words, or always the first or last name, is right exactly 50% of the time. In a separate check only one person is named, so matching the name is enough.

## Two primary tests (Bonferroni, 97.5% intervals)

**P1, content beyond format.** With the correct earlier passages supplied, top-1 accuracy at the final support: evidence-conditioned minus mismatched-evidence, averaged over three seeds. Percentile bootstrap over the 249 groups, 10,000 draws, seed 19.
- *Supported:* lower bound above 0 and all three seed estimates positive.
- *Detectable but below 5 points:* both conditions above and an upper bound below 5 points. We report a real effect too small to be useful, 5 points being the smallest we would consider useful.
- *Rejected:* upper bound below 5 points without support.
- Otherwise inconclusive.

The interval is conditional on the three fitted seeds. The sign check across seeds is a separate robustness condition. The contrast isolates the *link between question and earlier evidence*. That link includes topic and shared words, so P1 cannot separate name from relation; P2 does. Training on wrong evidence might also do harm. We therefore report the evidence-conditioned selector with the correct passages against the question-only control without a prefix, the input that control was trained on.

**P2, relation beyond names.** Accuracy of the evidence-conditioned selector on the four role versions, averaged over seeds and then within family. Student t interval over the 24 hand-written families, the unit of generalization. No family or wording is dropped after scoring.
- *Not interpretable* if accuracy with a single named person is below 80% in any of the four cells of wording by person.
- *Supported:* lower bound above 50%.
- *Rejected:* upper bound below 60%. If both hold we report a detectable effect below 60%, too small to call relation following.
- Otherwise inconclusive.

The same rules are applied to the **rank-2 update** as follow-up tests, interpreted as confirmatory only where the evidence-conditioned selector is supported.

**Consequences fixed now.** If P1 is rejected, recovery is format adaptation and we withdraw the claim that the update carries use of evidence. If P2 is rejected, we withdraw "chain-following" as a description of what was learned and describe it as name-linked evidence selection. If P2 is supported, the claim is role-sensitive scoring on these constructed single-sentence relations, not chain-following in general.

## Estimates without a decision rule

- **Format share of the iterative gap:** (mismatched − question-only) / (evidence − question-only), iterative recall@5 and recall@(gold+1). The rank-2 and vectors-only shares beside it, by seed.
- Final-support accuracy with no prefix and with the bridge names alone (compare GBR, arXiv 2612.06892).
- Utility against the question-only control in one-shot mode.
- Role accuracy by wording, mention order, their combination, family and seed. Share of items right in both role directions (chance 25%, compare SwitchIR, arXiv 2611.15417) and in all four versions. The HotpotQA starting point as reference.

## Precision and limits

If the paired difference has SD 0.45, 526 independent questions detect about 6 points at 97.5% confidence and 80% power; clustering raises this. With SD 10 points across families the P2 half-width is about 5 points. Three seeds show direction, not a variance estimate. P1 supplies annotated earlier passages, so it does not measure recovery from a wrong first pick. The role items are constructed, short and in English. Failing them shows that this selector does not use the relation there, not that no training could teach it.

## Priors

P1 supported (80%), effect 5 to 15 points. P2 rejected or below 60% (75%): the training data never contain a competing biography, so names suffice. Format share of the gap at least 70%.

## Budget and stopping

One free Colab T4 session, at most four hours, no paid API. Nine fits of about ten minutes and one scoring pass. Fits resume from checkpoints. Scoring runs once per selector. No outcome is inspected before `raw.jsonl` is complete, and no fit is repeated because of its score. Environment, hashes and deviations are recorded.

## Changes after the adversarial review, before any fit or score

The [review](../reviews/codex_exp19_controls.md) led to an exclusive outcome for small P1 effects, a stratified P2 gate, a normalized donor audit, a narrower reading of both tests and the wording-by-order table. We kept all 24 families, including the less direct paraphrases, because the shared-cue wording provides the direct version. The reviewed draft had no scores.
