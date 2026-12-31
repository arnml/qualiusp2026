# Evidence and registration audit

**2026-12-22.** [Exp19](exp19_evidence_controls/PROTOCOL.md) was registered at 9d1e9ee after [adversarial review](reviews/codex_exp19_controls.md). [Results](exp19_evidence_controls/README.md): evidence content matters beyond format (P1, +19.3 points). Role accuracy passed its threshold (P2, 57.6%), but the format control does as well, so use of the relation is not claimed.

[Exp20](exp20_role_contrast/README.md) is done (2026-12-24): role contrasts raise solved cases on unseen relations by 72.1 points, but the pattern in which another name precedes the verb is almost never solved (2.8%). There is no benefit on natural passages (−3.0 points).

[Exp22](exp22_intervening_names/README.md) is done: examples with intervening names give no useful gain on any of the three held-out constructions.

[Exp23](exp23_graft_four_hop/README.md) is done (2026-12-28): on the four-hop questions of exp13, the gain over one-shot selection is not reliable even for the full model. A rank-16 graft stays within 3 points of it and a rank-2 graft does not.

[Exp21](exp21_benefit_by_rank/README.md) is done (2026-12-24): all three registered tests passed. A rank-2 graft falls 6.1 points short of the full model when correct passages are supplied. Rank 16 recovers 5.4 of them and exceeds the harmless level by 13.4. Bridge names explain much of that benefit.

[Exp25](exp25_oracle_bridge/README.md) is done (2026-12-29): annotated bridge answers gain 8.9 points of exact sets over the question alone and pass the gate for stage 2 of the pilot; they do not beat the selector's own earlier picks.

[Exp26](exp26_answer_control/README.md) is done (2026-12-29): on the same checkpoint the annotated answers add 13.4 points of exact sets over the question alone, so the exp25 gate holds; the selector's own earlier picks add 16.1.

[Exp27](exp27_null_residual/README.md) is done (2026-12-30): a residual trained to be zero under wrong evidence is rejected in screening. The penalty removes most of its gain.

[Exp31](exp31_retained_gain/README.md) is done (2026-12-31): a rank-16 graft keeps the exact-set gain over one-shot selection in five models. [Exp30](exp30_beam_rejection/README.md) was dropped before registration. [Exp34](exp34_repair_check/README.md) found that dropping a wrong later pick and picking again, without training, does not pass its marks.

[Exp32](exp32_direct_lowrank/README.md) is done (2026-12-31): a rank-16 change trained directly on the one-shot selector reaches the full model in four of five models; ELECTRA is inconclusive, so the claim is not established.

Measured run times and pass counts are in [COMPUTE_TIMES.md](COMPUTE_TIMES.md).

**2026-12-15.** [Exp18](exp18_semantic_conditioning/README.md) tested 491 unused MuSiQue questions after [adversarial review](reviews/codex_exp18_semantic.md) and registration at 66cc047. The sensitivity interaction passed (+39.9 points). Preservation within three points of the full model remains unresolved. Two setup fixes preceded scoring.

Start with [the qualification map](../quali/EXPERIMENT_MAP.md). The [claim ledger](HYPOTHESES.md) tracks interpretation and the [chronology](EXPERIMENTS.md) preserves earlier decisions. Experiment numbers and relative paths are stable for pinned notebooks.

## Audit of the original sixteen studies

The first hash identifies the earliest protocol or design in Git. The second identifies a results commit. Commit order supports an audit of the record but cannot establish the wall-clock time of scoring. Retrospective records were added after results and confer no confirmatory status.

| Study | Design / results | Interpretation and reproduction boundary |
|---|---|---|
| 12 | 975371a / 9812727 | Matched comparison. Primary inconclusive, registered secondary recovery passed. Compact hits available. |
| 16 | 353fcd8 / 2cad286 | Fixed-rank replication. 2Wiki passed. HotpotQA met numerical criteria with an exclusion discrepancy. See [audit](exp17_hotpot_audit/PROTOCOL.md). |
| 13 | d071b74 / ffb66a8 | Four-hop gain differs by source. Hop-count routing failed. Keep source strata visible. |
| 14 | 11296db / 3ba2823 | Benefit routing passed its primary. Refit changes a secondary decision. |
| 15 | 61caae6 / 408de45 | Registered reader comparison with frozen selections already in the protocol commit. Subgroup informed by exp13 recall on the same questions. |
| 06 | df5c61f / 4b4352f | General fine-tuning contrast, different endpoint from conditioning. Needs A0 and A1 for reranking. |
| 09 | 51e2616 / c2288f3 | More pairs confound the iteration comparison. Superseded by exp12. |
| 11 | bf71534 / 07260ab | Initial low-rank comparison retains the exp09 confound. Registration contained a results placeholder. |
| 01 | retrospective / b526aa9 | Historical threshold baseline. Five selected cases are illustrative. External snapshot required. |
| 02 | retrospective / 95fb7b6 | Exploratory A1 token result. No equivalence test. Training artifacts live outside Git. |
| 03 | f0f955a / afd6cad | Probe gate stopped the original proposal. A failed probe cannot establish absence. See [discussion](exp03_weight_edit/PROBE_EXPLAINED.md). |
| 04 | design 718133b / 18bf71a | Staged and amended design. See original stage records. Retrospective protocol summarizes them. |
| 05 | retrospective / 825d057 | Descriptive failure analysis. Its pool is included in the exclusion audit. |
| 07 | e6b7a7f / 2317c10 | Separate scorer uses exp05 cache with frozen A1. Use the preregistered results file. |
| 08 | 0d1aa07 / ae48f3f | Recall ceiling made the primary untestable. Bottleneck interpretation is exploratory. |
| 10 | 49248b4 / 3d07721 | Stopping result depends on recall target. Adaptive-k addendum is exploratory. |

## Follow-up

[Exp17](exp17_hotpot_audit/PROTOCOL.md) was registered at 8e7ecc2 after the [adversarial review](reviews/codex_exp17_hotpot.md). It separates a retrospective analysis of exp16 from a fixed-rank evaluation on new question IDs. The [registered test](exp17_hotpot_audit/README.md) passed with 89.5% recovery on 700 questions after a full refit.
