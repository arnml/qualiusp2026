# Experiment 30: beam search with chain rejection (dropped before registration)

**Not run.** No model was fitted and no question scored.

The proposal trained the next-passage scorer to reject every extension of a wrong chain, so that a beam would drop it.
The [Codex pre-run review](../reviews/exp30_prerun_codex.md) pointed out that Beam Retrieval already trains this way,
and its [released trainer](https://github.com/canghongjian/beam_retriever/blob/main/retrieval/retriever_model.py)
confirms it (read on 2026-12-30): an extension is labelled positive only when the set `prefix + candidate` equals the
first gold passages. The paper's loss equations read as per-passage labels, which is what misled the draft.
BeamDR (Zhao et al., NAACL 2021) is an earlier precedent by the same review (not checked here).

So no outcome of this experiment could have been a new method. Exp27's last idea, search over several chains, is
closed without a run.
