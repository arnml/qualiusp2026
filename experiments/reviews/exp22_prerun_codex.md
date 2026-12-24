# Exp22 pre-run review (Codex, `gpt-6-sol`, read-only, 2026-12-24)

Both rounds came before registration and before any fit or score. The answers are in the last section of the [protocol](../exp22_intervening_names/PROTOCOL.md).

# Round 1: first draft (arms "varied" and "intervening", four patterns)

**MUST-FIX**

1. [cases.py](../../experiments/exp22_intervening_names/cases.py:59): The varied arm’s coordinated and participle passages use one sentence and, in coordinated cases, “it”; the intervening arm’s replacements use two sentences. A difference cannot be attributed to intervening names alone. Match sentence count, length, and pronoun use while varying name placement.

2. [test_cases.py](../../experiments/exp22_intervening_names/test_cases.py:48) and [PROTOCOL.md](../../experiments/exp22_intervening_names/PROTOCOL.md:29): Testing rules separately does not exclude a composite rule. A cue switch can choose the first name for relatives, the last name after “by” for possessives, the clause’s first name for nested cases, and the name after “According to” for reported cases. Add composite baselines and held-out wording variants before treating test 2 as evidence of role reading.

3. [cases.py](../../experiments/exp22_intervening_names/cases.py:61): The four held-out templates have fixed diagnostic words (“who once met,” “rival,” “whom … admired,” “According to”). Test 1 could pass through transfer from appositive/fronted cues on relative and nested cases alone. Vary the intervening constructions and their cue words independently; include cases where each cue predicts the wrong person.

4. [decide.py](../../experiments/exp22_intervening_names/decide.py:37) and [PROTOCOL.md](../../experiments/exp22_intervening_names/PROTOCOL.md:33): Averaging three patterns permits a large gain on one to conceal failure on two, or two gains to conceal harm on one. Report and set decision thresholds per pattern. Reword “rejected” as failure to establish a *10-point average gain*; it does not establish that examples cannot repair any failure.

5. [decide.py](../../experiments/exp22_intervening_names/decide.py:43): Rejecting test 2 when **any** of four ordinary 95% upper bounds is below 50% creates a multiple-testing problem. Use simultaneous intervals or a prespecified adjusted test. Add a power calculation over 40 relation clusters for both thresholds before fitting.

**OPTIONAL**

1. **Minor:** [cases.py](../../experiments/exp22_intervening_names/cases.py:106) checks exact verb overlap, while names, invented things, and cities recur across splits. Describe the result as generalization to new verbs and relations within a shared synthetic vocabulary; audit token or stem overlap if claiming broader vocabulary transfer. A blind human check of generated sentences would also catch awkward readings before scoring; I found no clear grammar-breaking template by inspection.

2. **Minor:** [score_arms.py](../../experiments/exp22_intervening_names/score_arms.py:62) uses the inherited low-rank routine, which retains every one-dimensional update even for “random” controls. State that limitation in the rank analysis or randomize those updates too.

# Round 2: registered design, before its last changes

## MUST-FIX

1. **A surface composite can pass both the gain and level tests.** In [cases.py](../../experiments/exp22_intervening_names/cases.py) and [test_cases.py](../../experiments/exp22_intervening_names/test_cases.py), a punctuation rule fits the intervening training arm and all three held-out constructions: for active verbs, choose the nearest preceding name, except choose the previous name when a comma separates that name from the verb; treat `, who VERB` as referring to the nearest name. For passives, choose the first name after `by`, except choose the second in `by B’s rival A`. Thus success on relative or possessive would not establish role reading. Register this composite and add held-out forms that defeat it before fitting. Review point 2 remains unresolved.

2. **“Absent from training” is not established.** [PROTOCOL.md](../../experiments/exp22_intervening_names/PROTOCOL.md) checks the constructed verb lists, while [train_arm.py](../../experiments/exp22_intervening_names/train_arm.py) also trains on 18,101 natural pairs. Audit those pairs for test verbs, phrases, and constructions; otherwise say “absent from constructed training.” This limits claims about generalization, including a negative result.

3. **The negative result cannot distinguish capability from exposure or sentence quality.** [PROTOCOL.md](../../experiments/exp22_intervening_names/PROTOCOL.md) makes adjacent a fair *word-matched exposure control*, resolving review point 1 for that comparison. But the intervening arm contains awkward fronted forms such as “Then married to B, A …,” and no dose or fluency control. Have speakers adjudicate and replace ambiguous or unnatural items; limit a null to this dose and these templates.

## OPTIONAL

4. **Minor:** [decide.py](../../experiments/exp22_intervening_names/decide.py) corrects six intervals and reports each construction separately, substantially resolving points 4–5. Its 40 hand-selected relations are not a random sample, so label the intervals conditional on this set and avoid population claims. The stated power is only a scenario calculation.

5. **Minor:** [PROTOCOL.md](../../experiments/exp22_intervening_names/PROTOCOL.md) links to a review file absent from `experiments/reviews/`. Add the record before running so the five claimed responses can be audited. Point 3 is resolved within the constructed templates; it does not rule out other surface cues.
