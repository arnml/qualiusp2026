# Experiment 37: how much of the iterative gain comes from following bridge names?

**DRAFT, written 2027-01-01. Not registered until committed. Nothing has run on a GPU.** AGENTS.md asks for an adversarial
review (recorded in `experiments/reviews/`) and a commit of this folder before running. Every mark below can still be changed
by the author until that commit, not after it.

Inference only, with the checkpoints of exp19. All questions come from the training file and have been scored before by these
same selectors, so this is a **diagnosis of why they behave as they do, not a confirmation** of any gain.

## Question

Sel-Evidence, which re-reads the question together with the passages it has already picked, finds more exact evidence sets
than Sel-Question in one shot. Hypothesis: much of that gain comes from following the bridge name from one passage to the
next. Two rivals: it reads the relation that the question asks for, or it reacts to any extra text.

Two predictions of the hypothesis: (1) writing the bridge name in a passage that is no evidence misleads the iterative
selector, and writing another name there does not; (2) taking the bridge name out of the next evidence passage removes much
of the gain.

## Questions, bridges and names

- **Questions:** exp36's selection, by the same code: the 1,156 questions of 3 and 4 hops of exp25 and 1,156 of two hops.
- **Bridge:** the annotated answer of an earlier subquestion that a later one refers to (`#n`). One per question: the last such
  link whose answer appears in the supporting passage of the later step, as whole words, in any case, with any kind of
  apostrophe; a number is not matched inside a longer one. Outer spaces and commas of the annotation are removed.
- **Control name:** the bridge of another question of the training file (the 1,000 fitted ones excluded), with the same number
  of words and the same kind (has a digit, starts with a capital, all capitals), that does not appear in this question or
  any of its 20 passages. Preferred, in order: no word of four letters or more in common with that text and an answer to
  the same relation or question word; then only the first; then only the second. Ties by a fixed hash.
- **Host:** the non-supporting passage that receives the sentence. The first in a fixed hash order among those that do not
  already contain the bridge (the name would add nothing there) and have at most 250 words (the sentence goes at the end and
  must survive the 512-token limit; `run.json` counts the edited hosts over it).
- Questions without a link, a match, a host or a control are left out, each with its reason in `allocation.json`.

## Conditions

| | Edit |
|---|---|
| original | none |
| inject_bridge | "This also concerns {bridge}." at the end of the host |
| inject_control | the same sentence in the same host with the control name |
| rename_all | bridge replaced by the control name in every passage, and in the question if present |
| break_chain | bridge replaced by the control name only in the supporting passage of the later step |

In each: **Sel-Evidence iterative** (k greedy steps, its own picks, as edited, after the question) and **Sel-Question one shot**
(top k), seeds 0 to 2, k = number of supports, exp26's pair-by-pair truncation. A pair whose text an edit leaves alone keeps
its score, so untouched passages add no numerical noise. Also saved, at no cost: the top k of Sel-Evidence's first step, which
is the same checkpoint without any pick in the query.

## Measure and decisions, fixed now

Exact set, mean of three seeds, over the questions that have all edits. 95% intervals from 10,000 bootstrap draws over linked
groups (seed 37); p values from sign flips of whole groups (100,000).

**Primary:** for the iterative selector, [drop under inject_bridge] minus [drop under inject_control]. The original condition
cancels: this is exact set under the control name minus exact set under the bridge.

| Result | Decision |
|---|---|
| at least **5 points** and lower limit above 0 | **supported:** the selector is misled by the bridge name itself |
| upper limit below 5 points | **rejected** at this size |
| otherwise | **inconclusive** |

One primary, so no correction. A missing model or seed gives "incomplete".

**Validity.** On the 1,156 questions of exp25, both selectors must choose the same set as the picks saved by exp26 on all but
0.5% of the questions, in every seed. If not, the decision is void.

**Secondary, Holm over six p values:**

1. the same injection contrast for the one-shot selector;
2. iterative minus one shot in that contrast;
3. and 4. how often the host is picked, bridge minus control, for each selector;
5. break_chain: [gain of iterative over one shot under break_chain] minus half of the original gain, against 0;
6. decoys: original gain in questions without a decoy minus gain in those with one. A decoy is a non-supporting passage that
   already contains the bridge.

**Mark for break_chain:** share of the original gain that is kept, with its interval. At least 50% speaks against names as the
main source; less speaks for it. Declared **invalid** if rename_all costs either selector more than 2 points, and undefined if
the original gain is not above zero (lower limit).

**Descriptive:** the injection contrast at Sel-Evidence's first step; drops of each condition; the share kept relative to
rename_all; per seed; by hops; with and without decoys; and only the questions where the control answers the same relation,
shares no word, the bridge is in the earlier passage, no part of the bridge is left in the later one, or no support was seen
in fitting. Groups linked over the whole file.

## What each outcome allows us to say

| Injection | break_chain | Sentence |
|---|---|---|
| supported, above one shot | keeps less than half | Most of the gain depends on the bridge name being repeated in the next passage, and the name alone is enough to mislead |
| supported | keeps half or more | The name misleads, but the gain does not rest mainly on it |
| rejected | keeps half or more | No evidence for name following at this size |
| rejected | keeps less than half | The name is needed but not enough: compatible with reading, where the name identifies the passage |

None shows that the selector "reasons" or does not. A careful reader also needs the name in break_chain: a low share alone
does not separate matching from reading. The injection does, because the added sentence answers no subquestion.

## Precision (approximate)

With a standard error of 1.0 to 1.6 points (1.6 is exp36's planning value for iterative minus one shot on these questions;
two versions of one selector should differ less), a true effect of exactly 5 points passes about half of the time, and 5.8 to
6.3 points are needed for 80%. A true renaming cost of zero could exceed the 2-point limit by chance in up to about 1 run in
10 per selector. The share kept is a ratio and will have a wide interval. Three seeds are held fixed.

## The case for the null, to be put to the reviewer

- **The sentence is unnatural.** It is the same with both names, so awkwardness cancels in the primary. It may still draw less
  attention than a natural mention: a null would hold for this sentence only. The decoy slice uses natural mentions, but is
  observational: decoy questions may be harder for other reasons.
- **The bridge fits the topic better than a random name.** The two names match in form and mostly in relation, not in topic or
  frequency. The one-shot selector and Sel-Evidence's first step see the same sentences without the earlier passages: if the
  effect comes from topic alone, it appears there too.
- **Two checkpoints.** Iterative and one shot differ in training as well as in procedure. The first step of Sel-Evidence has the
  same weights.
- **An injected name is a real clue.** Preferring a passage that names the bridge is reasonable. The claim is about what the
  selector uses, not that it is wrong to use it. The harm is counted only when a true support is lost.
- **Renaming is exact text only.** Surnames, acronyms and pronouns stay, so break_chain understates the dependence on names; the
  slice with no part left checks this. Renaming can also make false or odd sentences; rename_all measures that cost, but
  only when the change is consistent across passages.
- The host never contains the bridge, and only one of up to 18 distractors is edited.
- Names in the questions dropped for lack of an exact match are often paraphrases, where following names is harder. The result
  holds for questions with the name repeated.

## Budget

One Kaggle T4. **Estimated 45 to 75 minutes, not measured.** About 480,000 pair scores for the original condition and roughly the
same again for the four edits (guessed from the edits: only changed pairs are scored), so about 1 million, at the 350 to 480
passes per second seen in exp26 and earlier runs. Ceiling if nothing could be reused: 2.3 million passes, about 1.9 hours.

## How to run (after review and commit)

1. Smoke, about 5 minutes (estimate): in a copy, set `SMOKE = True`, change the kernel id, push. 49 questions, one seed, no
   decision. Do not read its scores.
2. `kaggle kernels push -p .` from this folder.
3. `python exp37_kaggle.py --analyze <downloaded folder>` recomputes `results.json` from the saved files with numpy only.

Saved after every model and seed, so a crash keeps what was done: `raw.jsonl` (picks in order, per question, condition and
model), `run.json` (start, end, GPU, passes, versions, hashes, failures), `parity.json`. Also `allocation.json` (names, host,
passages and flags per question).

`python3 -B test_code.py REPO/experiments [--full]` checks the script without a GPU.

## What was tested without a GPU (2027-01-01)

Name matching and replacement on tricky cases (punctuation, parentheses, apostrophes, numbers, accents, backslashes); the choice
of link, host and control and every reason to drop a question; the number of passages changed by each condition on 2,240 invented
questions; the same 2,312 questions as exp36; decisions, Holm and false-positive rates on synthetic outcomes; the whole script,
full size, with tiny random models, its picks against a plain loop, and a lost model. A planted selector that only counts shared
words is detected (injection 6.5 points, one shot 0.1, 18% of the gain kept). That checks the code, not the hypothesis.

The edits alone, with no model, were also run on the 1,000 **development** questions of MuSiQue distributed with HippoRAG, to see
real names: 950 usable, 49 without an exact match, 1 without a control; 37% with a decoy; 80% with a control of the same relation;
part of the bridge left in 35%. No rule depends on any score there. The `clean` and all-capitals rules came from reading them.

**Not tested:** a GPU, Kaggle, the real checkpoints, the real training file (its drop counts are unknown), speed, memory.
