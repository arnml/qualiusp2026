# Experiment map for the qualification text

**Purpose:** record which experiments the text uses, and where, so the rest can be revisited later. The source of truth for each experiment is `experiments/expNN_*/README.md`. Claim status comes from `experiments/HYPOTHESES.md`.

## Reading paths

- **RQ1, functional recovery** — start with exp12. Exp11 and exp06 provide earlier contrasts with different controls.
- **RQ2, evidence sensitivity** — planned. No completed experiment isolates semantic use from input-format adaptation.
- **RQ3, replication** — exp16 trains separate updates. Cross-model transfer is open.
- **RQ4, utility** — exp12, exp13, exp15 and exp14 compare deployment choices. Exp02 and exp07–10 explain the original cost problem.
- **Historical record** — the appendix indexes all sixteen studies. Directory names remain stable for pinned notebooks and protocols.

## Used in the text

| Exp | What | Chapter / section | Status | Key number |
|---|---|---|---|---|
| exp02 | 22.7M cross-encoder selector (A1) on HotpotQA | Ch. 5.7 | E (unregistered) | 68–77% fewer tokens, no significant F1 difference (gpt-5.4-mini) |
| exp07 | Adaptive stopping on HotpotQA | Ch. 5.8 | C | −57 / −71 tokens at recall 0.90 / 0.95 |
| exp08 | A1 on MuSiQue: the one-shot ranker is the bottleneck | Ch. 5.9 | E (primary not testable) | top-10 full recall 0.68 |
| exp09 | In-domain fine-tuning and iterative reranking | Ch. 5.9 | confounded, then N at matched data | recall@5 0.682 → 0.750; confounded |
| exp10 | Adaptive stopping on MuSiQue; Adaptive-k addendum | Ch. 5.8 | C at 0.95; N for the iterative stop signal | 1,554 tokens / 20 passes at recall 0.95 |
| exp06 | A1 − A0 delta is low-rank, mid-layer | Ch. 5.3 (context) | C, mostly known | rank 4 → 80% |
| exp11 | The iteration change is rank 2 | Ch. 5.3 | C | 84.7% [74, 96] |
| exp12 | Pair-matched control; rank-2 recovery under iterative inference | Ch. 5.1 | primary N, secondary C | +0.040 n.s.; rank 2 → 86.8% |
| exp13 | Fresh 4-hop confirmation; 4-hop cascade | Ch. 5.4 | C (4-hop); N (cascade) | +0.055 [+0.007, +0.102] |
| exp15 | Answer F1 on ≥ 3-hop (order-controlled) | Ch. 5.5 | C | +0.076 F1 [+0.041, +0.112]; top 5 beats all paragraphs with 69% fewer tokens |
| exp14 | Benefit-router cascade | Ch. 5.6 | C (primary); secondary b fragile | +0.027 recall@5 vs one-shot at 41 of 74 passes |
| exp16 | Rank-2 replication on 2Wiki + HotpotQA | Ch. 5.2 | C (replicates) | rank 2 → 97.1% (2Wiki), 92.1% (HotpotQA); random ≤ 22% |

## Historical studies (appendix only)

| Exp | What | Why not in the text now | Revisit if |
|---|---|---|---|
| exp01 | Training-free hop gate (Noise-Gate sequel) | superseded by the learned selector | a training-free baseline is needed |
| exp03 | Linear probe on A0 | over-claimed; corrected by the PI | interpretability chapter |
| exp04 | LLM weight editing (Astra, Opus): compression ties Wanda, no repair | off the main line | a chapter on LLM-driven model editing |
| exp05 | Failure anatomy (unnamed bridge paragraphs) | motivation only; could be cited in Ch. 1 | error-analysis section |

## Proposed work

See [Chapter 6](chapters/06_plan.tex) for priorities and decision rules. Reserve independent data first. Next-hop sensitivity, component removal, seed robustness and four-hop graft performance precede optional routing improvements. These proposals are not registered protocols.
