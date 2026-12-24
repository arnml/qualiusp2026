# Experiment 22: does the model fail on intervening names for lack of examples? (registered before any fit or score)

## Why

In [exp20](../exp20_role_contrast/README.md), contrasting examples taught a small reranker who did what, but only when the right name stands next to the asked verb. It solved 2.8% of the cases of the form "A, a friend of B, founded X". Its training passages were all of the easy kind. The failure may come from the examples or from the model.

## Arms

Both start at the HotpotQA selector (A1) and use the exp20 recipe: 18,101 evidence pairs plus 5,120 constructed pairs, one epoch, seeds 0–4. The wrong candidate is always the other person named in the passage. One eighth of the constructed passages is active, one eighth passive, and six eighths contain one of six phrases that name the other person (*after meeting, a friend of, inspired by, unlike, a neighbour of, a student of*).

| Arm | Sentences with a phrase |
|---|---|
| Adjacent | "After meeting B, A founded X." always |
| **Intervening** | Half of them "A, after meeting B, founded X.", each phrase in both positions |

The arms share questions, people, relations, candidates and **words**. In 960 of 2,560 passages the word order differs, and nothing else does. In the adjacent arm the name next to the verb is always right. In the intervening arm that rule is right in 62%, and so is the rule that takes the first name of the sentence.

## Evaluation

Forty relations with 80 verbs absent from the constructed training passages and from exp20, 10 cases each. The invented names and cities are shared with training. Three constructions are absent from the constructed training passages, each in two forms with the same words:

| Construction | The other name between | The right name beside the verb |
|---|---|---|
| Report | A, according to B, founded X. | According to B, A founded X. |
| Relative | A, who once met B, founded X. | B once met A, who founded X. |
| Possessive | X was founded by B's rival A. | X was founded by A, B's rival. |

A case is **solved** only if the right person wins in all sixteen comparisons: both forms, two role assignments, two sentence orders and both verbs. The phrase therefore never tells who is right.

**Natural training text** ([natural_audit.txt](natural_audit.txt)). Both arms also train on the same natural pairs, so exposure there cannot explain a difference between them. In its 15,301 texts, 60 of the 82 verb forms occur (median 2 texts), and forms close to the three constructions occur in at least a few texts each. The level of the intervening arm is therefore not evidence of learning from the constructed passages alone. The gain is.

**Surface rules** ([test_cases.py](test_cases.py)). None of eight single rules solves any construction. Two composite rules fit every training passage of the intervening arm:
- take the name that opens the sentence, if one does, or else the name next to the verb;
- take the name before the verb, but go one name back if a comma stands between them.

Both solve report and fail relative and possessive. **Success on report alone therefore shows only transfer to a new phrase.** A rule with an exception for each test construction would solve all three. No finite test excludes such rules. The training passages give no reason to form them, and we limit the claim to these constructions.

## Decisions

Each construction is decided apart, so a gain in one cannot hide a failure in another. Six t intervals over the 40 relations, seeds averaged, at 99.17% each (Bonferroni, 95% together).

**Gain** (intervening minus adjacent, share of cases solved). *Supported:* lower bound above 10 points and all five seeds positive. *Rejected:* upper bound below 10 points. Otherwise inconclusive.

**Level** (intervening arm). *Mostly solved:* lower bound above 50%. *Mostly not solved:* upper bound below 50%. Otherwise inconclusive.

A construction counts as **taught** if its gain is supported and it is mostly solved. Exp20 allowed a claim for any interval above zero. That rule was too weak, so here the claim needs a minimum share.

| Outcome | Conclusion |
|---|---|
| All three taught | In these three constructions, the model learns from examples to pick who did what across an intervening name, which none of the tested rules explains |
| Only report taught | It transfers to new phrases, as the composite rules would. No claim about reading the role |
| Some other subset | We name the constructions that are taught and those that are not |
| All three gains rejected | At this dose and with these sentences, such examples give no gain of 10 points on any construction. This does not show that the model is unable to learn it. More examples and a larger model are the next tests |

No outcome shows that the model reads relations in natural text.

## Descriptive

Every pattern in both arms, by seed. Natural top-1 on the 301 exp20 steps and iterative recall@5 on the 526 exp19 questions, intervening minus adjacent. Both sets have been scored in earlier experiments, so they give no confirmatory evidence. If any gain is supported: share of held-out cases kept when the whole update (intervening minus A1) is truncated to ranks 1 to 32, against random matrices of equal rank and norm. Both include the full bias and normalization changes.

## Precision and limits

If the share of solved cases varies between relations with SD 25 points, each comparison has 80% power for a true value about 14 points beyond its threshold (24 points of gain, 64% solved). With SD 35 it needs 20 points beyond. Smaller effects may end inconclusive.

One architecture, English, one dose, invented people and short sentences. We chose the constructions after seeing exp20. We wrote the relations by hand, so the intervals describe variation between relations of this kind and not a population of relations. The constructions are fixed. The sentences were written with an AI tool, and no speaker has rated how natural they are. The possessive is the hardest case by design: no constructed training passage has a second name after "by".

## Priors

Gain supported: report 85%, relative 45%, possessive 15%. All three taught: 7%. Only report taught: 40%.

## Budget and stopping

Kaggle, two T4s, at most three hours of session. Ten fits of about five minutes. Each seed is scored in its own process and its file is written once, when complete. Nothing is read before all five files exist, and no fit is repeated because of its score. Hashes, versions and deviations are recorded.

## Review before running

An adversarial review by Codex (`gpt-6-sol`) is in [reviews/exp22_prerun_codex.md](../reviews/exp22_prerun_codex.md). The first round covered an earlier draft with other arms and patterns. Its five required points changed the design before registration:

1. The control had other sentence structures. Now both arms have the same words, and only the order differs.
2. A composite of rules could pass. We added one and state what it solves. Success now needs both word orders of each construction. Other composites remain possible.
3. Phrases predicted the answer. Now each phrase occurs in both positions, in training and in the test.
4. An average could hide a failure. Now each construction has its own decision, and the wording of a rejection is limited to a gain of 10 points.
5. Multiplicity and power. The six intervals are corrected together and the power is stated.

The second round judged the new design. It accepted the control and the separate decisions, and raised three more points:

6. A composite rule with punctuation and exceptions could pass. We added its comma rule, which solves report only. The full rule needs one exception per construction, so we narrowed the claim instead. **Resolved in part.**
7. "Absent from training" ignored the natural pairs. We counted verbs and constructions there and corrected the wording.
8. A null could come from the dose or from awkward sentences. We replaced one phrase and limited the wording of the null. No independent speaker checked the sentences. **Resolved in part.**
