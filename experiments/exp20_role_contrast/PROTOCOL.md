# Experiment 20: can role contrasts teach a small reranker the relation, and does it matter? (registered before any fit or score)

## Why

Exp19 found that training with evidence did not teach a selector which person holds the requested role. Exploratory analysis suggests a cause. The earlier passage names both the next support and a competitor in 2.3% of our training steps, so names nearly always suffice. Here we add examples in which they do not.

SwitchIR (arXiv 2611.15417) already trained embedding models on reversed relations and saw transfer to other relation families. Min et al. (ACL 2020) repaired word-order heuristics in BERT with inverted pairs. Ralev et al. (arXiv 2604.16351) found that such negatives can hurt ordinary retrieval. We do not claim the idea. The open part, as far as our search shows, is a **small cross-encoder** that reads the relation in **previously selected evidence**, and its effect on **natural** next-passage selection.

## Arms

All start at the HotpotQA selector (A1) and use the exp12 recipe on the same 18,101 evidence pairs, plus 5,120 extra pairs (22%), half of them positive. One epoch, seeds 0–4.

| Arm | Extra pairs |
|---|---|
| Ordinary | The same MuSiQue questions, one right and one other wrong passage per draw |
| Name-sufficient | Constructed passages naming two people. The wrong candidate is a third person, absent from the passage |
| **Role-contrast** | The same constructed queries and right candidates. The wrong candidate is the other person in the passage |

The last two arms differ only in the wrong candidate. Forty relations, 16 draws, two sentence patterns (active and passive). Every passage is asked about both of its verbs, every person holds each role equally often, and both orders appear equally often. No name, position or verb predicts the label.

The role-contrast negatives are also harder, since both people are in the passage. Test 1 is not affected, because its score compares two people who are both named. Test 2 could be: a gain there may come from learning to reject a named competitor, not from reading the relation.

## Evaluation

**Constructed.** Forty other relations, 10 cases each. No kind of thing or verb is shared with training. The question has another wording. Four sentence patterns are absent from training. A case counts as solved only if the right person wins in **all eight** comparisons: two role assignments, two orders, and questions about both verbs. Exchanging the roles never changes the words, and the same passage has a different answer when the other verb is asked. Share of cases solved by surface rules ([test_code.py](test_code.py)):

| Rule | Coordinated | Participle | Appositive | Fronted | Both last two |
|---|---|---|---|---|---|
| First name, or last name | 0% | 0% | 0% | 0% | **0%** |
| Prefers one verb whatever is asked | 0% | 0% | 0% | 0% | **0%** |
| Name nearest to the asked verb | 100% | 33% | 0% | 100% | **0%** |
| First name in the sentence of the asked verb | 0% | 0% | 100% | 0% | **0%** |

- Appositive: "A, a friend of B, founded X. B, a friend of A, audited X."
- Fronted: "After meeting B, A founded X. After meeting A, B audited X."

These two traps defeat opposite rules. Only solving both for the same people counts as evidence for the relation.

**Natural.** Every step of the exp19 reserve whose correct earlier passages name, by title, a competing candidate that the question does not name: 301 steps, 264 questions, 116 linked groups (`natural.json`, built without scores). In 72 steps the next support is named too, and in 229 only the competitor is. Measure: top-1 accuracy with the correct earlier passages. These questions leave the reserve. The other reserve questions remain unscored.

**Ordinary selection.** Iterative recall@5 on the 526 exp19 test questions, with no earlier use of these arms.

## Decisions (95% intervals, fixed order)

**Test 1, relation.** Solved cases on unseen relations and patterns, role-contrast minus name-sufficient, averaged over seeds. t interval over the 40 relations.
- *Supported:* lower bound above 0 and all five seeds positive. If the upper bound is also below 10 points we add *below 10 points*. It is still support.
- *Rejected:* upper bound below 10 points without support. Otherwise inconclusive.
- *Wording:* we say **relation** only if the interval for cases solved in both traps at once is also above 0. Otherwise we say that a surface rule is not excluded.

**Test 2, natural benefit.** Confirmatory only if test 1 is supported. The set is selected by titles. The competitor need not be a plausible answer, so this measures accuracy when a competitor is named. It does not show that the relation was used. The 72 steps that also name the next support are reported apart. Natural top-1, role-contrast minus name-sufficient, bootstrap over the 116 groups, 10,000 draws.
- *Supported:* lower bound above 0 and at least four of five seeds positive. *Rejected as useful:* upper bound below 3 points. Otherwise inconclusive.

**Test 3, no harm.** Separate from the sequence. Recall@5, role-contrast minus ordinary, bootstrap over 249 groups. *No harm* if the lower bound is above −3 points. *Harm* if the upper bound is below −3. A claim of practical value needs tests 2 and 3.

## Consequences

| Outcome | Conclusion |
|---|---|
| 1 rejected | Contrasts at this size and dose do not teach the relation to this model |
| 1 supported, trap not | It learned something that a surface rule could explain. No claim about relations |
| 1 and trap supported, 2 not | The relation can be taught, but we show no benefit on natural multi-hop data |
| 1, trap, 2 and 3 supported | Contrasts teach the relation, and the same training improves natural selection when a competitor is named |

## Rank (descriptive, read only if test 1 is supported)

Rank 1, 2, 4, 8, 16 and 32 truncations of role-contrast − name-sufficient, added to name-sufficient, against random matrices of the same rank and norm. All include the full bias and normalization changes. The question is two-sided: published evidence does not favour a higher or a lower rank for such skills. We report the smallest rank that keeps 80% of the gain.

## Comparison and descriptive estimates

`BAAI/bge-reranker-v2-m3` (568M parameters, pinned revision), zero-shot, on the constructed and natural sets. It asks whether size alone solves the task. It was not tuned on our data, so it is not a contest between methods. Also: the grid of seen and unseen relations and patterns, accuracy per version, natural accuracy without the earlier passage, results by kind of natural step, role-contrast against ordinary on natural steps, all seeds.

## Precision and limits

If the difference between relations has SD 25 points, 40 relations detect about 11 points at 80% power. On the natural steps, a paired SD of 0.3 after averaging seeds gives about 5 points before clustering, so smaller benefits will be missed. The natural set uses titles, so it misses aliases, and names may still suffice in some steps. Failure there may mean that the relation was not learned or that it was not needed. One architecture, English, one dose of contrasts.

## Priors

Test 1 supported 70%; both traps above 0 40%; test 2 supported 15%; no harm 80%. Rank for 80% of the gain: 4 or more, 55%.

## Budget and stopping

One free Colab T4, at most five hours in total, resumable. Fifteen fits of about seven minutes. The two models that need no fit are scored first, as a test of the code; their results are not read. No paid API. Nothing is read before `raw.jsonl` is complete and no fit is repeated because of its score. Hashes, versions and deviations are recorded.

## Review before running

An adversarial review by Codex (`gpt-6-sol`; the model used for exp19 was no longer available) is in [reviews/exp20_prerun_codex.md](../reviews/exp20_prerun_codex.md). Its five required changes were made before registration:

1. A supported effect below 10 points stays supported in the later decisions.
2. The first trap could be solved without the verb. There are now two traps in which both people act, and both verbs are asked.
3. The claim of test 2 is limited to steps with a named competitor.
4. Resumed scoring checks inputs, model hashes and lengths, and replaces the file whole.
5. The public model runs before the fits, with small batches, longest first.

## Deviations

- **2026-12-24, before any fit or score: the run uses Kaggle instead of Colab** ([kaggle/](kaggle/exp20_kaggle.py)), because Colab's usage limits had stopped exp21 twice. The pinned commit, start model, fitting, scoring and analysis code are the registered ones.
- **Two T4s instead of one.** Each fit is its own process on one GPU. Scoring is split by seed (0 to 2, and 3 and 4) and joined before the analysis. Arms of the same seed may run on different GPUs of the same type.
