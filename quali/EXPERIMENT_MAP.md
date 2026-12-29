# Experiment map for the qualification text

**Names in the text.** Sel-MSMARCO = A0, Sel-HotpotQA = A1, Sel-Question-8k = M1, Sel-Evidence = M1-iter, Sel-Question = M1-ctrl, Sel-Mismatched = `mismatched` (exp19). Protocols, code and checkpoints keep the original codes.

**Purpose:** record which experiments the text uses, and where, so the rest can be revisited later. Follow the links to each report or probe discussion. See the [claim ledger](../experiments/HYPOTHESES.md) for status.

## Reading paths

- **RQ1, functional recovery** — start with exp12. Exp11 and exp06 provide earlier contrasts with different controls.
- **RQ2, evidence sensitivity** — exp18 tests predecessor sensitivity. Exp19 separates format, name and relation: content matters beyond format, use of the relation is not shown.
- **RQ3, replication** — exp16 trains separate updates. Cross-model transfer is open.
- **RQ4, utility** — exp12, exp13, exp15 and exp14 compare deployment choices. Exp02 and exp07–10 explain the original cost problem.
- **Historical record** — the appendix indexes the original studies and follow-up audit. Directory names remain stable for pinned notebooks and protocols.

## Used in the text

| Exp | What | Chapter / section | Status | Key number |
|---|---|---|---|---|
| [exp02](../experiments/exp02_cross_encoder/README.md) | 22.7M cross-encoder selector (A1) on HotpotQA | Ch. 5.7 | E (unregistered) | 68–77% fewer tokens, no significant F1 difference (gpt-5.4-mini) |
| [exp07](../experiments/exp07_chain_selector/README.md) | Adaptive stopping on HotpotQA | Ch. 5.8 | C | −57 / −71 tokens at recall 0.90 / 0.95 |
| [exp08](../experiments/exp08_musique/README.md) | A1 on MuSiQue: the one-shot ranker is the bottleneck | Ch. 5.9 | E (primary not testable) | top-10 full recall 0.68 |
| [exp09](../experiments/exp09_iterative_rerank/README.md) | In-domain fine-tuning and iterative reranking | Ch. 5.9 | confounded, then N at matched data | recall@5 0.682 → 0.750; confounded |
| [exp10](../experiments/exp10_adaptive_iterative/README.md) | Adaptive stopping on MuSiQue; Adaptive-k addendum | Ch. 5.8 | C at 0.95; N for the iterative stop signal | 1,554 tokens / 20 passes at recall 0.95 |
| [exp06](../experiments/exp06_skill_size/README.md) | A1 − A0 delta is low-rank, mid-layer | Ch. 5.3 (context) | C, mostly known | rank 4 → 80% |
| [exp11](../experiments/exp11_iteration_skill/README.md) | The iteration change is rank 2 | Ch. 5.3 | C | 84.7% [74, 96] |
| [exp12](../experiments/exp12_matched_control/README.md) | Pair-matched control; rank-2 recovery under iterative inference | Ch. 5.1 | primary N, secondary C | +0.040 n.s.; rank 2 → 86.8% |
| [exp13](../experiments/exp13_cascade/README.md) | Fresh 4-hop confirmation; 4-hop cascade | Ch. 5.4 | C as registered but not robust to linked questions (4-hop); N (cascade) | +0.055 [+0.007, +0.102]; with linked groups resampled [−0.018, +0.133] |
| [exp15](../experiments/exp15_answer_f1/README.md) | Answer F1 on ≥ 3-hop (order-controlled) | Ch. 5.5 | C | +0.076 F1 [+0.041, +0.112]; top 5 beats all paragraphs with 69% fewer tokens |
| [exp14](../experiments/exp14_benefit_router/README.md) | Benefit-router cascade | Ch. 5.6 | C (primary); secondary b fragile | +0.027 recall@5 vs one-shot at 41 of 74 passes |
| [exp16](../experiments/exp16_rank2_replication/README.md) | Rank-2 replication on 2Wiki + HotpotQA | Ch. 5.2 | 2Wiki passed, HotpotQA numerical pass with exclusion discrepancy | rank 2 → 97.1% (2Wiki), 92.1% (HotpotQA); random ≤ 22% |
| [exp17](../experiments/exp17_hotpot_audit/README.md) | Exclusion audit and new evaluation | Ch. 5.2 | registered test passed | 89.5% [78.8, 100] on 700 new questions, 88.6% on 335 retrospective questions |
| [exp18](../experiments/exp18_semantic_conditioning/README.md) | Predecessor sensitivity | Ch. 5.1 | C for interaction, exploratory preservation unresolved | +39.9 points [34.2, 45.6] on 491 questions |
| [exp19](../experiments/exp19_evidence_controls/README.md) | Mismatched-evidence control and role reversal | Ch. 4 and 5.1 | both registered tests passed; the second is not claimed, because the control scores the same | content +19.3 points [14.4, 24.4]; role accuracy 57.6% [51.2, 64.0] |
| [exp20](../experiments/exp20_role_contrast/README.md) | Role-contrast training | Ch. 4 and 5.1 | test 1 C, claimed in part; test 2 rejected; test 3 inconclusive | solved cases +72.1 points [69.8, 74.3]; both traps 2.6%; natural −3.0 [−5.6, −0.4] |
| [exp21](../experiments/exp21_benefit_by_rank/README.md) | Benefit of evidence by graft rank | Ch. 5.1 | C (three tests in sequence) | rank 2 −6.1 points against the full model; rank 16 +13.4 [8.6, 18.3] over the harmless level |
| [exp23](../experiments/exp23_graft_four_hop/README.md) | Do the grafts keep the four-hop gain? (reanalysis of the exp13 questions) | Ch. 5.4 | N (not established) | full − one shot +3.8 [−4.2, 12.6]; rank 16 − full −1.3 [−2.8, 0.2]; rank 2 − full −5.2 [−8.9, −1.1] |

## Historical studies (appendix only)

| Exp | What | Why not in the text now | Revisit if |
|---|---|---|---|
| [exp01](../experiments/exp01_hop_gate/README.md) | Training-free hop gate (Noise-Gate sequel) | superseded by the learned selector | a training-free baseline is needed |
| [exp03](../experiments/exp03_weight_edit/PROBE_EXPLAINED.md) | Linear probe on A0 | a failed probe cannot establish absence of a representation | interpretability chapter |
| [exp04](../experiments/exp04_astra_edit/README.md) | LLM weight editing (Astra, Opus): compression ties Wanda, no repair | off the main line | a chapter on LLM-driven model editing |
| [exp05](../experiments/exp05_failure_anatomy/README.md) | Failure anatomy (unnamed bridge paragraphs) | motivation only; could be cited in Ch. 1 | error-analysis section |

## Exploratory summary

[recovery_summary.py](../experiments/reviews/recovery_summary.py) computes the intervals against one-shot selection and the table of Section 5.1 on evidence use, from saved outcomes of experiments 12 and 16 to 19.

[linked_group_intervals.py](../experiments/reviews/linked_group_intervals.py) recomputes the MuSiQue intervals that treat questions as independent, over linked groups ([output](../experiments/reviews/linked_group_intervals.txt)); Chapter 5 quotes them beside the registered intervals.

## Proposed work

See [Chapter 6](chapters/06_plan.tex) for priorities and decision rules. Reserve independent data first. Replication of sensitivity, component removal, seed robustness and a four-hop graft test on reserved questions precede optional routing improvements. The others are not registered protocols.
