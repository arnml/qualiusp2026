# Exp31: second opinion on the first draft (Claude Opus subagent, 2026-12-30)

Asked for by the author. A summary written by the main session, of a report on the unregistered first draft ("is what a
graft recovers mostly repair?").

- **Do not register as written.** With recall@5 and a one-shot baseline, "more than half is repair" could hardly fail:
  on exp21's levels even a perfect graft passes it.
- **Recall@5 hides the gain.** On the exact set, computed from exp21's raw file, rank 2 is +9.5 [4.8, 14.4] over
  one-shot selection, rank 16 +14.2 [9.7, 18.8], the full model +14.4 [9.9, 19.1]. The main session recomputed these
  and agrees (lower limits 4.7, 9.6 and 9.8 with another bootstrap seed).
- **Better question:** how much of the gain over one-shot selection a low-rank graft keeps, on other questions, with the
  rank 2 plus random control. The registered protocol follows this, and keeps the other starting models.
- On beam search: agrees with dropping exp30, and points to SetCE (arXiv 2607.05712) and arXiv 2610.40409 as further
  prior work (not read by the main session).
