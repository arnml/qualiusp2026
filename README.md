# Chain-Following as a Low-Rank Skill in Multi-Hop Retrieval

Master’s qualification research by Arnold Moya Lavado, advised by Prof. Dr. Anna Helena Reali Costa at Escola Politécnica, Universidade de São Paulo (PPGEE).

**Can a small cross-encoder learn to follow evidence chains through a compact weight update?** A search for shorter prompts led to a more specific problem. If the first ranking misses a bridge passage, changing the stopping rule alone cannot recover it within the same budget. We study how a 22.7M-parameter MiniLM selector adapts to queries that include earlier evidence.

[Qualification source](quali/main.tex) · [Evidence by question](quali/EXPERIMENT_MAP.md) · [Terminology](research/TERMINOLOGY.md) · [Research plan](research/ROADMAP.md)

## What the estimates mean

On MuSiQue, two models saw the same training pairs in the same order. Only one saw previous evidence during training. Adding two singular components per update matrix and the full bias and normalization changes to the control recovered **86.8% of the recall gap under iterative inference**.

| Selector | Inference | Full-support recall@5 |
|---|---|---:|
| Control | Iterative | 40.75% |
| Control plus rank-2 update | Iterative | 70.25% |
| Full conditioning model | Iterative | 74.75% |
| Control | One-shot | 70.75% |

[Experiment 12](experiments/exp12_matched_control/README.md) estimates recovery as (70.25 − 40.75) / (74.75 − 40.75). Its registered secondary passed. The primary comparison of full iteration with one-shot selection was inconclusive (+4.0 percentage points, 95% CI −0.5 to +8.5). [Experiment 18](experiments/exp18_semantic_conditioning/README.md) tested the role of the supplied passage on 491 two-hop questions.

Replacing a same-question distractor with the correct predecessor improved next-passage accuracy by 40.3 percentage points for the graft and 0.4 for the control. The **39.9-point interaction** passed the registered test (95% CI 34.2–45.6). Against an empty prefix the graft gained 8.6 points with correct evidence and lost 31.8 with the distractor. Shuffling the correct passage cost only 4.1 points. The graft was less sensitive than the full model, and preservation within three points remains unresolved. Whether it follows the requested relation when entity names are held fixed is still open. A [name-matching rule](experiments/exp18_semantic_conditioning/name_rule.py) reaches 77.2% on the same questions, against 76.6% for the graft. [Experiment 19](experiments/exp19_evidence_controls/README.md) separated input format, name matching and relation use. With correct evidence, training on matching evidence adds **19.3 points** over a control trained on the evidence of other questions (97.5% CI 14.4–24.4). That control alone recovers 55% of the iterative gap, so about half of the gap is format. When only the roles of two people are exchanged, accuracy is 57.6%, no better than the control, so use of the relation is not shown.

[Experiment 16](experiments/exp16_rank2_replication/README.md) measured 97.1% recovery on 2Wiki and 92.1% on HotpotQA with separate updates and a dataset-specific cutoff. The HotpotQA test included 665 questions from an earlier exploratory pool. On the other 335, retrospective recovery was 88.6%.

[Experiment 17](experiments/exp17_hotpot_audit/README.md) refitted the models and tested **700 HotpotQA questions that no earlier study had used**. The rank-2 graft recovered **89.5%** of the iterative gap (95% CI 78.8–100). The control, graft and full model succeeded on 577, 654 and 663 questions. One-shot selection succeeded on 658. The low-rank result concerns the conditioning update under iterative inference.

[Experiment 21](experiments/exp21_benefit_by_rank/README.md) separated repair from benefit on 870 further MuSiQue questions. Most of what rank 2 recovers is repair of the harm that earlier passages do to the control. Rank 16 also carries almost all of the benefit of correct passages (+13.4 points, 95% CI 8.6–18.3), much of which bridge names can explain.

[Experiment 23](experiments/exp23_graft_four_hop/README.md) reread the 566 four-hop questions with their shared subquestions taken into account. The gain of iterative over one-shot selection is then not reliable (+3.8 points, 97.5% CI −4.2 to 12.6). A rank-16 graft stays within 3 points of the full model; rank 2 does not.

[Experiment 20](experiments/exp20_role_contrast/README.md) trained on contrasting roles. The selector then solves 72% of cases with unseen relations, against 0% for a control that differs only in the wrong candidate. It fails when another name stands between the person and the verb, and natural next-passage accuracy falls by 3.0 points (95% CI 0.4–5.6).

[Experiment 25](experiments/exp25_oracle_bridge/README.md) asked, without training, what an ideal bridge would add on three- and four-hop questions. Annotated bridge answers gain 8.9 points of exact evidence sets over the question alone (95% CI 4.8–13.1), which passes the registered gate. They do not beat the selector's own earlier passages (−2.7 points, 95% CI −6.9 to 1.5).

[Experiment 26](experiments/exp26_answer_control/README.md) added the missing control. Against the same selector with the question alone, the annotated answers gain 13.4 points (95% CI 9.4–17.4), so the gate holds. The selector's own earlier passages gain 16.1.

[Experiment 27](experiments/exp27_null_residual/README.md) screened a method of our own, a correction on the frozen question-only selector trained to be zero under wrong evidence. It is rejected: exact sets reach 42.1%, against 58.1% for ordinary concatenation trained on the same items.

[Experiment 31](experiments/exp31_retained_gain/README.md) compared low-rank grafts with one-shot selection on exact evidence sets, on 718 mostly two-hop questions. In five small cross-encoders the iteratively trained selector gains 11.8 to 26.0 points over one-shot selection, and the rank-16 graft stays within 3 points of it in every one.

[Experiment 32](experiments/exp32_direct_lowrank/README.md) trained the rank-16 change directly on the one-shot selector. It stays within 3 points of the fully trained model in the four smaller cross-encoders, but not clearly in ELECTRA (4.3 points below), so the claim is not established across models.

[Experiment 37](experiments/exp37_name_swap/README.md) edited the names in the texts. Writing the bridge name in a passage that is no evidence costs the iterative selector 2.4 points of exact sets more than writing another name (95% CI 1.7–3.1), below the registered 5, so an effect of that size is rejected. The second registered test, on removing the name from the next passage, came out undefined.

[Experiment 38](experiments/exp38_decoy_names/README.md) asked why a wrong passage that repeats the bridge name beats the next evidence passage. Giving the decoys and the supporting passages different names raises the iterative selector's exact sets by 7.8 points (95% CI 5.8–10.1) over giving them the same name; the selectors that see no earlier pick show no such effect. Renaming also changes other things in a passage, and no other name was renamed as a placebo.

[Experiment 39](experiments/exp39_decoy_negatives/README.md) then trained with every decoy among the negatives. It did not gain 3 points of exact set over a control that uses wrong passages sharing other words with the question (−1.4 points, 95% CI −3.1 to +0.2). This covers one dose (3.5% of the training pairs) on 1,000 questions and one epoch.

The full iterative model improved four-hop recall by 5.5 percentage points and answer F1 by 0.076 on questions with at least three hops. The [claim ledger](experiments/HYPOTHESES.md) records subgroup selection, null results and uncertainty.

## Verify from a public clone

With uv installed, run this from the repository root.

~~~sh
uv run --project experiments/exp17_hotpot_audit --frozen python verification/verify.py
~~~

[Verification instructions](verification/README.md) distinguish checks on saved outcomes from full model reproduction. Training uses a free Colab T4 and external checkpoints. Reader experiments also require the specified reader or saved responses.

## Navigate the record

- [Experiment index and registration audit](experiments/README.md) links the scientific questions to the original evidence. The [chronological log](experiments/EXPERIMENTS.md) retains earlier objectives.
- [Research methods](quali/chapters/04_method.tex) define the comparisons. [Chapter 6](quali/chapters/06_plan.tex) separates the core dissertation from extensions.
- [Revision history](quali/REVISION_LOG.md), [reviews](experiments/reviews/) and [AI use](experiments/AI_USE.md) document how the work was checked.
- [Archive](archive/) preserves original template materials and early plans. [Reading notes](references/) supplement the [master bibliography](bibli.bib).

Edit the linked sources in [quali/](quali/). Copy bibliography changes into that folder. Commit and push, refresh changed linked files and compile only in Overleaf with pdfLaTeX and [quali_main.tex](quali_main.tex).
