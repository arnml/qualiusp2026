# Addendum to READING_PLAN.md: three more checks

Added on 2027-01-02 after a second, skeptical review of the protocol and code by a model, and before I saw any exp39 score.
All three are exploratory and have no mark (read_exp39_extra.py).

1. Leave one seed out: the decision recomputed five times on four seeds. Five seeds say little about seed variation.
2. The new random arm, seeds 0 to 2, beside exp38's saved picks in every cell (iterative, first step, one shot, four name
   conditions). The run replays only one saved checkpoint, iterative, text as written.
3. "Supports in no training pair": the run builds that slice from the random arm's negatives only (exp39_kaggle.py, where
   `trained` is set), but the other arms put other passages in the pairs. The slice is recomputed against the pairs of all
   three marked arms (needs manifest.json and the training file).
