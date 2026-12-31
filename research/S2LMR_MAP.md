# S2LMR and what surrounds it (searched 2026-12-31)

How this was built: S2LMR and arXiv 2610.40409 read from their arXiv HTML; other entries only from abstract or listing
pages, as marked. Searched Google Scholar, ACL Anthology (first page) and IEEE Xplore (first page of 28 results, titles
only, nothing clearly close). A search of this size can miss work. Nothing here is a registered plan.

## What S2LMR is

[Hu and Ji, arXiv 2611.28995](https://arxiv.org/abs/2611.28995) (21 Nov 2026,
[project page](https://fujump.github.io/s2lmr_page/); code and checkpoints "coming soon"). A supervised bi-encoder that
retrieves one chunk per hop from a long context. It trains the whole encoder; **it is not a low-rank method**. Three
changes to the usual recipe:

| Change | Ablation on BabiLong QA3 (Fact EM, full 0.99) |
|---|---|
| Negatives are all chunks of the same context, not in-batch | 0.28 without |
| Candidate positions relative to the passages already picked | 0.11 without |
| Later hops trained on gold prefixes (teacher forcing), not predicted ones | 0.95 without |

Reported cost: 2.25 h on one A6000 on BabiLong QA3, against 54.4 h for their Q-RAG rerun.

**Limits read from the paper itself**
- The three ablations are on BabiLong QA3 only.
- Positions are switched off on HotpotQA and MuSiQue, so there the method is same-context negatives plus teacher forcing,
  with no ablation of either.
- On supporting-fact exact match Beam Retriever is above it on both (0.94 vs 0.90; 0.69 vs 0.67). The numbers for Beam
  Retriever are taken from its paper.
- The teacher-forcing comparison arm ("in the spirit of" Beam Retriever) does not say how extensions of a wrong prefix
  are labeled.
- Stated future work is one sentence: heterogeneous corpora, with evidence spread over different sources.

## The closest tension: what to train on after a mistake

[Qiu et al., arXiv 2610.40409](https://arxiv.org/abs/2610.40409) (29 Oct 2026,
[code](https://github.com/yausankit/on-policy-state-training)) reports the **opposite direction**: training on the states
the retriever reaches itself beats teacher forcing (complete evidence in the top 5 on MuSiQue 50.5 vs 44.6, one seed for
that ablation). S2LMR does not cite it. The two are not the same comparison:

| | S2LMR | Qiu et al. |
|---|---|---|
| Label in a state that holds a wrong passage | not stated | the earliest missing gold passage; other gold masked (recover) |
| Pool | up to about 10M tokens of one context | a corpus, top-100 negatives |
| Encoder | whole encoder | 0.6B, **LoRA** on the query side |
| Metric | Fact EM, as many picks as supports (main tables) | coverage with more picks than supports |

Their other findings: synthetic wrong passages give about half of the gain; own states collected once add little beyond
that; refreshing them each epoch gives the rest.

A third rule exists: Beam Retriever's released MuSiQue trainer
([labels](https://github.com/canghongjian/beam_retriever/blob/main/retrieval/retriever_model.py#L199-L239)) rejects every
extension of a wrong prefix, as found in our [exp30 review](../experiments/reviews/exp30_prerun_codex.md).

## Neighbours

| Work | What it does | Read |
|---|---|---|
| [MDR, Xiong et al. 2020](https://arxiv.org/abs/2009.12756) | bi-encoder, question plus retrieved passages | cited by S2LMR |
| [Beam Retrieval, Zhang et al., NAACL 2024](https://aclanthology.org/2024.naacl-long.96/) | cross-encoder, beam, all hops trained together | abstract; labels in exp30 review |
| [BeamDR, NAACL 2021](https://aclanthology.org/2021.naacl-main.368.pdf) | next passage trained against beam-mined wrong chains | exp30 review only |
| [Q-RAG, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/file/372dee09e0c3c17df69d990b4735adac-Paper-Conference.pdf) | embedder trained with RL; S2LMR's main baseline; 16 citations on Scholar | abstract |
| [GRITHopper, EACL 2026](https://aclanthology.org/2026.eacl-long.5/) | 7B dense multi-hop retriever; answers added after retrieval help training | abstract |
| [SetCE, arXiv 2607.05712](https://arxiv.org/abs/2607.05712) | scores whole evidence sets, not one passage at a time | abstract |
| [BridgeRAG, arXiv 2604.03384](https://arxiv.org/abs/2604.03384) | no training; an LLM judges candidates given the bridge passage | abstract |

No paper citing S2LMR was found on Scholar.

## What could be done on top

1. **Which rule for wrong states, and does pool size change the answer? (recommended)** Same encoder, data and budget;
   gold prefixes, own states with *recover* labels, own states with *reject* labels; small and large pools; report both
   exact sets with k picks and coverage with extra picks. It puts the two 2026 results on one footing. Neither paper
   compares recover with reject. Cheap with a small encoder. Risk: the answer may be "recover wins when the metric allows
   extra picks", which is modest. The metric point is our own exp27 lesson: with exactly k greedy picks, one wrong pick
   already loses the set.
2. **S2LMR's pieces on MuSiQue and HotpotQA**, where the paper ablates nothing. Mostly a replication; small on its own.
3. **Does a teacher-forced retriever use what the prefix says?** Apply our exp19 and exp21 controls (swapped evidence,
   names only). Uses what we already have. S2LMR's checkpoints are not out; a reimplementation would be needed.
4. **Stopping and unordered gold sets.** S2LMR already proposes both, so less room.

**Screen for direction 1 ([exp33](../experiments/exp33_recovery_room/README.md)):** room to recover from a wrong first pick is 4.6
points, under the mark of 5 set before counting. A second, non-blind look finds 14.9 points of room after wrong later
picks, which does not show that recovery training would help. Dropping the wrong later pick and picking again, without
training, then failed its marks ([exp34](../experiments/exp34_repair_check/README.md)): 4.2 points recovered, and the
wrong pick is poorly spotted.

## Where this leaves low rank

Low-rank adapters are already an ordinary training tool here (Qiu et al.). Our exp31 and exp32 are measurements of how
much of iteration fits in a low-rank change; they are not a competing method. They can be a section of the text without
being the contribution.
