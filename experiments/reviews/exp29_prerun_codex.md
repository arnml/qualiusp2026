## Exp29 — adversarial pre-run review

**Null:** Magnitude truncation already captures the useful directions at rank 2. Supervised component selection can improve generic ranking or prefix tolerance without preserving more evidence-specific information. The proposed safeguards do not exclude either explanation.

### Serious confounds

1. **Benefit versus repair.** Exp21 explicitly distinguished these. Functional could beat SVD by three points under every condition and advance without increasing sensitivity to evidence. Report paired intervals for functional-correct minus Sel-Question-empty and the interaction `(functional − SVD)correct − (functional − SVD)empty`. Require positive evidence for the interaction before claiming improved evidence use.

2. **Distractors are an imperfect negative control.** Unlike exp19’s matched donors, same-question distractors can supply useful names, differ in length and alter truncation. Removing them also eliminates potential hard negatives. Audit bridge-name overlap, token lengths and truncation by condition. Add a names-only diagnostic at rank 2. Exp21 obtained 77.5% with names alone versus 72.6% with correct passages.

3. **Calibration distribution differs substantially.** Three-hop questions constitute 50% of calibration but 15% of evaluation. Exp21 found markedly weaker rank-2 benefit on three-hop questions. Predeclare hop-specific contrasts and justify the calibration weighting. Check cross-split connectivity through the whole training file and repeat intervals using whole-file groups, following exp26.

4. **Equal rank permits unequal update magnitude.** Skipping leading components necessarily reduces retained squared singular mass. Generic shrinkage could explain gains. Report retained Frobenius energy and add a norm-matched, rescaled SVD diagnostic. One random draw per seed provides little evidence against arbitrary component choice.

### Objective and related work

The gradient score predicts local cross-entropy changes, whereas decisions concern top-1 accuracy after simultaneous additions across matrices. Check predicted versus realized calibration loss changes and report selection overlap with correct-only. The componentwise penalties also penalize individually harmful directions even when other directions compensate.

The local literature note establishes substantial prior overlap with AdaRank, Zero Sum SVD and SVD-Surgeon. The defensible contribution is the controlled evidence-conditioned application. **Correct-only is the essential comparator for the proposed penalty.** Predefine what improvement over it would justify retaining the penalty.

### Decision rules

- The three-point threshold derives from a different candidate pool. Re-estimate the full-versus-SVD deficit on the new task and report absolute benefit and remaining deficit.
- A three-point estimate with a lower bound barely above zero establishes uncertain materiality. Preserve exp21’s distinction between detectable and demonstrably material gains.
- Safeguard noninferiority may dominate power given the stated 3.6-point illustrative half-width. Report discordance and precision separately for each safeguard. An inconclusive result should remain inconclusive.

**Recommendation:** Proceed as an exploratory screen after freezing these diagnostics. An advance warrants independent confirmation. Reused questions and outcome-informed margins cannot support a confirmatory claim.

## Handling before scoring

The first read-only Codex call reported shell access issues. A second read-only call received the full draft, literature note and exp19 and exp21 reports inline and independently raised the interaction, overlap, energy, gradient and precision concerns. The review above is from the first call.

Whole-file connectivity linked 42 of the initial 128 calibration questions to evaluation groups. Excluding those groups and refilling by the same hash order resolved that overlap. The protocol now uses 237 groups throughout, two interactions, an absolute benefit contrast, a norm-matched rank-2 control and a rule for retaining penalties. The budget prioritizes these diagnostics over a names-only arm, extra calibration fits and checks of loss linearity. Name cues, truncation, the calibration mix and joint effects of components remain limits.
