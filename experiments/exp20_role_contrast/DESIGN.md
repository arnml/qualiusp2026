# Experiment 20: can a reranker be taught the relation, and at what rank? (draft, not registered)

**Hypothesis.** Multi-hop training data let a selector succeed by matching names, so evidence training strengthens names and leaves the relation untaught (exp19, exploratory). Role contrasts in training should teach the relation.

## Training arms

All start at the HotpotQA selector and see the same 18,101 evidence pairs, plus the same number of extra pairs.

| Arm | Extra pairs | Rules out |
|---|---|---|
| Ordinary | More MuSiQue pairs | "It is only more data" |
| Name-sufficient | Constructed passages. The wrong candidate is a person **absent** from the passage | "It only learned your templates" |
| Role-contrast | **The same queries and right candidates.** The wrong candidate is the other person **in** the passage | – |

The last two arms differ only in the wrong candidate. Both role assignments and both orders appear equally often, so neither names nor position predict the label.

## Tests

1. **Unseen relations and sentence patterns:** role accuracy, role-contrast minus name-sufficient, relation as the unit. Beating chance is not enough.
2. **Natural passages:** unused MuSiQue steps where the earlier passage names the next support and a competitor.
3. **No harm:** ordinary full-support recall is non-inferior.
4. **Rank:** recovery of the role gain and of the name gain at ranks 1, 2, 4, 8 and 16.

## Questions an examiner will ask

| Question | Answer in the design |
|---|---|
| Does the control do as well? | The decision uses the difference from the control |
| Did it memorize the templates? | Test relations and patterns are absent from training; the name-sufficient arm sees the same texts |
| Does it matter outside invented text? | Test 2 |
| Did ordinary retrieval suffer? | Test 3 |
| Is it one lucky run? | Several seeds, all reported |
| Why this many relations? | Power calculation from the exp19 variance between relations |
| Why not a larger model or another method? | Comparison to be fixed after the literature review |
| What would reject it? | No gain over the name-sufficient arm on unseen relations |
| And if it learns constructed text only? | Report that the skill does not transfer |

Open until registration: thresholds, seeds, number of relations, comparison methods, count of natural items.
