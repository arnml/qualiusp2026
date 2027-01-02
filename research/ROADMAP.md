# Dissertation scope

[Chapter 6](../quali/chapters/06_plan.tex) is the scientific plan. The [claim ledger](../experiments/HYPOTHESES.md) tracks completed tests. A plan becomes a registration only when a reviewed protocol and fixed splits have been committed before evaluation.

## Core

1. Audit exposure and reserve disjoint questions before follow-up work. Include training pools, descriptive samples and the [exp17 allocation](../experiments/exp17_hotpot_audit/README.md). Its 700-question test passed. Only 722 validation IDs remained outside the audited HotpotQA sets at that point.
2. Exclude the [491 experiment 18 IDs](../experiments/exp18_semantic_conditioning/manifest.json) from reuse. [Exp19](../experiments/exp19_evidence_controls/PROTOCOL.md) found that evidence content matters beyond format and did not show use of the relation. Its allocation file lists the questions kept in reserve. [Exp20](../experiments/exp20_role_contrast/README.md) then trained on reversed roles: it works on simple sentences, fails when another name precedes the verb, and does not help natural selection. Next: contrasts with intervening names, and natural steps that need the relation. Replicate predecessor sensitivity on that reserve.
3. Repeat the matched contrast across seeds and controls. Measure the vector-only update and remove leading components.
4. [Exp21](../experiments/exp21_benefit_by_rank/README.md) found that rank 2 is compact for repair and that rank 16 carries almost all of the benefit. Compare direct low-rank training against extraction, now at ranks 2, 8 and 16. [Exp23](../experiments/exp23_graft_four_hop/README.md) tested the grafts on the exp13 four-hop questions: rank 16 is within 3 points of full iteration, rank 2 is not, and no gain over one-shot selection is demonstrated, even for the full model. A test on reserved four-hop questions needs linked groups in its power calculation; the reserved sample is probably too small.
5. Confirm a limited family of claims on reserved data with multiplicity control. Report uncertainty even if the available four-hop sample is small.

[Exp25](../experiments/exp25_oracle_bridge/README.md) passed the gate for stage 2 of the chain-training pilot, and [exp26](../experiments/exp26_answer_control/README.md) showed that the annotated answers add 13.4 points on the same checkpoint. The oracle answers still do not beat iteration (−2.7). Before stage 2: take iteration, not the question alone, as the comparison to beat, and revisit the 3-point margin, since these groups detect only about 6.7 to 8.2 points.

[Exp27](../experiments/exp27_null_residual/README.md) rejected the null-on-wrong-evidence correction. Under greedy selection a wrong earlier pick already loses the exact set, so a method aimed at robustness to wrong evidence needs a metric or a search where that robustness can count.

[Exp31](../experiments/exp31_retained_gain/README.md) showed that on exact sets the rank-16 graft keeps the gain over one-shot selection in five models (mostly two-hop). Recall@5 had hidden that gain. Open: longer chains.

[Exp32](../experiments/exp32_direct_lowrank/README.md) trained the rank-16 change directly (core item 4). It reaches the full model in the four smaller models but not clearly in ELECTRA, so the claim is not established. Its leads over full fine-tuning came with uneven tuning; [exp35](../experiments/exp35_fair_tuning/PROTOCOL.md) is registered to test that and has not run.

[Exp34](../experiments/exp34_repair_check/README.md) tried a repair without training, dropping a wrong later pick and picking again. It failed both marks, so it is not pursued for this selector.

[Exp37](../experiments/exp37_name_swap/README.md) edited names in the texts. An injected bridge name misleads the iterative selector by less than the 5 points registered, and the test of removing it from the next passage was voided by its own renaming check. The large fall seen there is a description, not a result; a design that separates it from the disruption of renaming is still needed.

[Exp38](../experiments/exp38_decoy_names/README.md) swapped names between supporting passages and decoys. Sharing the chain's name is part of why decoys win once earlier picks are in the query (7.8 points). It does not say what a fix should be: the next step is a training experiment with the negative sampling controlled, against which any new method must be measured.

[Exp39](../experiments/exp39_decoy_negatives/README.md) is that training experiment. Its mark was rejected: putting the decoys among the negatives (3.5% of the pairs) did not gain 3 points over a shared-word control (−1.4 [−3.1, +0.2]). Training on all negatives, described with no mark and with about 2.5 times the pairs, gained 5.4 points over random negatives, so a new method has to be compared against that too. Registering it retired 98 questions that exp37 had scored from the [exp21](../experiments/exp21_benefit_by_rank/allocation.json) reserve: 431 remain ([list](../experiments/exp39_decoy_negatives/retired.json)).

## Extensions

Cross-checkpoint transfer, a stronger benefit router and another reader depend on data and compute. Activation mediation remains a separate research direction. A negative sensitivity result narrows the interpretation to adaptation to conditioned inputs.
