# Terminology

| Term | Use in this study |
|---|---|
| Evidence conditioning | Include previously selected passages in the query used to score a candidate. This defines the input. |
| Conditioning update | Difference between weights of full fine-tunes with and without earlier evidence, matching the pairs and their order. Includes responses to length and format. |
| Rank-r graft | Add the leading r singular components of each update matrix to the control, retaining vector changes in full. Rank applies per matrix. |
| Functional recovery | Fraction of the recall gap between full and control models closed by a graft, with all three run iteratively. Small denominators increase uncertainty. |
| Functional rank | Smallest tested rank reaching the tuning threshold, here 80%. Report held-out decision criteria separately. A fixed-rank replication tests sufficiency, not minimality. |
| Predecessor sensitivity | Difference in next-support top-1 accuracy when the annotated predecessor replaces a length-matched same-question distractor. Both are removed from the common candidate pool. |
| Sensitivity interaction | Predecessor sensitivity of the graft minus that of the matched control on the same questions. Lexical matching or distractor interference can contribute. |
| Chain-following | Using the meaning of earlier evidence to identify later support. This interpretation requires a content-sensitive test. |
| Chain adapter | Proposed module learned directly for iterative selection. Distinguish it from post-hoc extraction by SVD. |
| Utility | Difference in recall or reader performance against the one-shot control. Report prompt tokens and selector passes separately. |

Use “percentage points” for absolute differences between rates. Use “percent recovery” for a ratio. No weight-rank result identifies a single activation direction.
