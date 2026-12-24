# Claim ledger (started 2026-11-15)

**Rule:** A **confirmatory** test must be designated in advance with a fixed decision rule. This is the primary unless the protocol explicitly designates a confirmatory secondary, as in [exp12](exp12_matched_control/PROTOCOL.md) for H9. The H6 primary failed independently of that secondary outcome. Everything else is **exploratory** and must be re-tested in a new pre-registered experiment before it is claimed.

**Status:**
- **C** = passed a pre-registered confirmatory test (primary unless explicitly marked secondary)
- **C?** = confirmed but confounded or not replicated
- **N** = registered criterion not met. A non-significant difference alone does not establish equivalence
- **E** = exploratory only
- **K** = known in the literature (see `LITERATURE_POSITIONING.md`)

| ID | Claim | Exp | Status | Replicated? | Open threat |
|---|---|---|---|---|---|
| H1 | A fine-tuned 22.7M selector cuts LLM tokens 68–77% with F1 differences not significant vs top-10 (HotpotQA) | exp02 | E (no PROTOCOL.md; not pre-registered), K in spirit | no | one dataset; no Adaptive-k baseline |
| H2 | LLM weight editing compresses A1 but ties Wanda; it does not repair A0 | exp04 | Staged design, tie on compression and no repair | Opus replicates | one editor per track |
| H3 | The A1 − A0 delta is low-rank (rank 4 recovers 80%), not sparse; it sits in L3–L4 | exp06 | C, mostly K | no | magnitude-sparse is a weak baseline; one model |
| H4 | A learned adaptive stop saves tokens vs a threshold (HotpotQA) | exp07 | C, K | no | Adaptive-k: weak in BRACIS (cosine, F1 0.627) and on our cross-encoder scores (exp10 addendum, E) |
| H5 | On MuSiQue the one-shot ranker is the bottleneck | exp08 | E (primary not testable) | – | – |
| H6 | An iterative ranker beats one-shot at recall@5 (0.750 vs 0.682) | exp09, exp12 | **N at matched data** (exp12: +0.040 [−0.005, +0.085], p = 0.11; +0.03 in all 3 seeds) | 3 seeds | 4-hop +0.19 (p = 0.036) is E, needs re-test |
| H7 | Adaptive stopping beats fixed k on M1-iter at recall 0.95 | exp10 | C at 0.95, N at 0.90 | no | dev300 τ is noisy |
| H8 | The iterative score is a better stop signal than one-shot | exp10 | **N** | – | – |
| H9 | The iteration change is low-rank (r* ≤ 8) | exp11, exp12, exp16 | **C** (D_it rank 2: 84.7% [74, 96]; exp12 registered secondary, matched D rank 2: 86.8% [78, 96]) | 2 deltas | one seed per delta, spectral analysis and repeated controls pending |
| H10 | The iteration change sits in L3–L4 like H3 | exp11 | C (dev300 rule), flatter profile | no | keep-only grafts overlap (sum ≈ 180%) |
| H6-4hop | On ≥ 4-hop chains, conditioning-trained iteration beats matched one-shot | exp13 | **C** (+0.055 [+0.007, +0.102], p = 0.035, n = 566; strata +0.139 / +0.020) | 3 seeds positive | heterogeneous; 3-hop gain on fresh dev is E |
| H11 | A 4-hop router on one-shot features makes a useful cascade | exp13 | **N** (vs one-shot +0.009 n.s.; vs iterative −0.043) | – | the router predicts hop count, not iteration benefit |
| H14 | Rank-2 recovery replicates with separate matched updates (2WikiMultiHopQA, HotpotQA) | exp16 | **Numerical criteria met with HotpotQA exclusion discrepancy** (2Wiki 97.1% [94.1, 100]; HotpotQA 92.1% [81.6, 102.8]; random 3% / 22%, noise −3%) | 3 datasets with exp12 | HotpotQA overlap with exp05 pool (665/1,000 test), see exp17. One family, single draws |
| H15 | HotpotQA recovery persists outside the earlier pools | exp17 | **C** (77/86 net gains, 89.5% [78.8, 100], n = 700) | Registered refit, one update | One-shot 658 vs graft 654. Same family and dataset. No causal estimate of exposure |
| H16 | The graft increases sensitivity to the correct predecessor over the control and benefits from it vs a same-question distractor | exp18 | **C** (+39.92 points [34.22, 45.62], graft +40.33 [35.44, 45.21]) | 491 two-hop questions, one refitted pair | Graft minus full −5.91 [−9.37, −2.44]. Exploratory preservation unresolved. Lexical cues and interference remain. A bridge-name rule scores 77.2% against 76.6% for the graft (E, [name_rule.json](exp18_semantic_conditioning/results/name_rule.json)) |
| H17 | Iterative training teaches use of evidence content beyond tolerance to the input format | [exp19](exp19_evidence_controls/README.md) | **C** (+19.3 points [14.4, 24.4], 97.5%) | 526 two- and three-hop questions, 3 seeds | Format alone recovers 54.7% of the iterative gap. Rank 2 against the question-only control without prefix: +1.2 [−4.5, 6.9] |
| H18 | The selector uses which entity holds the requested role, beyond matching names | [exp19](exp19_evidence_controls/README.md) | Threshold passed (57.6% [51.2, 64.0], chance 50%), **not claimed** | 24 relation families, 3 seeds | The mismatched control reaches 58.9%. All four versions right: 6.4%, guessing 6.25%. The rule should have included the controls |
| H19 | Contrasting examples can teach a small reranker the relation stated in selected evidence, on unseen relations and sentence patterns | [exp20](exp20_role_contrast/README.md) | **C** (+72.1 points [69.8, 74.3]), **claimed only in part** | 40 unseen relations, 5 seeds | Both traps together 2.6% [1.3, 3.9]. The appositive pattern is at chance per comparison (47.1%). A rule based on the adjacent name is not excluded |
| H20 | The same training improves natural next-passage selection when a competitor is named | [exp20](exp20_role_contrast/README.md) | **Rejected** (−3.0 points [−5.6, −0.4]) | 301 MuSiQue steps, 5 seeds | Recall@5 against ordinary training −2.0 [−3.9, −0.2], inconclusive for the 3-point limit |
| H21 | Most of what the rank-2 graft recovers is repair of harm; it keeps only part of the gain from correct passages | [summary](reviews/recovery_summary.txt) | Exploratory | Exp18 (491 questions): −10.4 points [−13.6, −7.1]. Exp19 (526 others, 3 seeds): −8.3 [−11.1, −5.7] | Not a special loss: on a common scale, 84.0% of accuracy against 86.9% of recall (difference not reliable). No loss with bridge names only. [Exp21](exp21_benefit_by_rank/PROTOCOL.md) tests it by rank |
| H22 | Components 3 to 16 carry accuracy with correct passages that rank 2 lacks, and rank 16 gives a benefit over the harmless level | [exp21](exp21_benefit_by_rank/README.md) | **C** (−6.1 [−7.7, −4.6]; +5.4 [4.0, 7.0]; +13.4 [8.6, 18.3]) | 870 questions, 3 seeds, 5 random draws per seed | Much of the benefit is available from bridge names. No reliable gain over one-shot recall (+2.8 [−0.5, 6.2]) |
| H23 | Rank 2 recovers at least 80% of the recall gap on reserved questions | [exp21](exp21_benefit_by_rank/README.md) | Secondary, not rejected (92.2% [86.9, 97.1]) | 870 questions, 3 seeds | Most of the gap is repair |
| H24 | Training examples with intervening names teach the selector who did what across another name, in constructions absent from the constructed training passages | [exp22](exp22_intervening_names/PROTOCOL.md) | Registered, not run | 40 relations, 5 seeds, 3 constructions | Success on the report construction alone would only show transfer to a new phrase |
| H12 | A router trained on iteration benefit gives a useful cascade (beats one-shot at ≤ 50 passes) | exp14 | **C** (+0.027 [+0.016, +0.039], p = 5e-6, 40.8 of 74 passes; local re-run +0.023, p = 1e-4) | router refit in 2 environments | models re-trained (behaviour identical on exp12 test); train-distribution sample, mostly 2-hop; non-inferiority to always-iterative is fragile (−0.0065 vs −0.0105) |
| H13 | The long-chain recall gain reaches the answers (F1, ≥ 3-hop, order-controlled) | exp15 | **C** (+0.076 [+0.041, +0.112]) | 2 reader draws | subgroup chosen from exp13 recall on the same set |

**Multiplicity:** The studies have about twelve registered primary tests and a separately designated secondary recovery test in exp12. No family-wide correction has been applied across this sequence. The qualification proposes an independent confirmation set and Holm correction across at most three claims. The protocol is pending.
