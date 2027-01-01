# Experiment 37: how much of the iterative gain comes from following bridge names?

**Registered by the commit of this version, written 2027-01-01, before any GPU run.** Reviewed by Codex
(`../reviews/exp37_prerun_codex.md`); the author approved the changes to the marks before this commit. The draft that came
with the study is in the history.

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
cancels: this is exact set under the control name minus exact set under the bridge. The **harm** is exact set original minus
exact set under inject_bridge.

| Result | Decision |
|---|---|
| contrast at least **5 points**, its lower limit above 0, **and** lower limit of the harm above 0 | **supported:** writing the bridge name misleads the selector |
| upper limit of the contrast below 5 points | **rejected** at this size |
| otherwise | **inconclusive** |

One primary, so no correction. A missing model or seed gives "incomplete".

**Gain for break_chain:** iterative Sel-Evidence minus **the first step of the same checkpoint** (top k with no pick in the
query), so that only the picks differ. The gain over Sel-Question, another checkpoint, is descriptive.

**Mark for break_chain:** [gain under break_chain] minus half of the original gain, with its interval.

| Result | Decision |
|---|---|
| upper limit below 0 | **less than half** of the gain is kept |
| lower limit above 0 | **half or more** is kept |
| otherwise | **inconclusive** |
| rename_all changes the exact set of either selector by more than 2 points, up or down, or the lower limit of the original gain is not above 0 | **undefined** |

The share kept is a ratio and is descriptive. The 2-point limit reads the point estimate; the interval is reported with it.

**Grouping.** Each of the two marks is computed with linked groups over the evaluated questions and again with groups over
the whole file. It holds only if both give the same answer; otherwise it is inconclusive.

**Validity.** On the 1,156 questions of exp25, both selectors must choose the same set as the picks saved by exp26 on all but
0.5% of the questions, in every seed. This is checked for each model and seed right after its original condition, before any
edit is scored; the first failure stops the run. A void run reports no contrast and no mark. The two-hop questions and the
edits have no saved reference.

**Secondary, Holm over six p values:**

1. the same injection contrast for the one-shot selector;
2. iterative minus one shot in that contrast;
3. and 4. how often the host is picked, bridge minus control, for each selector;
5. break_chain: [gain over the same checkpoint's first step under break_chain] minus half of the original one, against 0;
6. decoys: original gain of iterative over one shot in questions without a decoy minus gain in those with one. A decoy is a
non-supporting passage that already contains the bridge.

**Descriptive:** the injection contrast at Sel-Evidence's first step; drops of each condition; the share kept, also relative
to rename_all and to the gain over one shot; per seed; by hops; with and without decoys; only the questions where the control
answers the same relation, shares no word, the bridge is in the earlier passage, no word of the bridge is left in the later
one, or no support was seen in fitting; and how often the bridge (the control under rename_all) survives truncation in the
query of the step after the earlier passage was picked.

## What each outcome allows us to say

| Injection | break_chain | Sentence |
|---|---|---|
| supported | less than half | Writing the bridge name in a passage that is no evidence costs the iterative selector exact sets, more than another name does; and with the name taken out of the next evidence passage, less than half of the gain from its own picks is left |
| supported | half or more | The name misleads, and at least half of the gain survives taking it out of the next passage |
| rejected | half or more | This sentence shows no name-specific effect of 5 points, and at least half of the gain survives the edit |
| rejected | less than half | The gain is sensitive to the edit of the next passage; the cause is not settled |
| inconclusive | any | Nothing about the injection; the break_chain result is stated alone |
| supported or rejected | inconclusive or undefined | Only the injection result is stated |
| void or incomplete | | Nothing |

"More than the one-shot selector" is added only if secondary 2 is positive after Holm. No cell shows that the selector
"reasons" or does not, and none shows that names explain the gain over one-shot selection. The added sentence answers no
subquestion but can still be a topical clue, so the injection alone does not separate matching names from reading.

## Precision (approximate)

With a standard error of 1.0 to 1.6 points (1.6 is exp36's planning value for iterative minus one shot on these questions;
two versions of one selector should differ less), a true effect of exactly 5 points passes about half of the time, and 5.8 to
6.3 points are needed for 80%. A true renaming cost of zero could exceed the 2-point limit by chance in up to about 1 run in
10 per selector in each direction. The harm condition and the two groupings can only lower the chance of "supported";
none of this was simulated for the break_chain mark. Three seeds are held fixed.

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

## Limits stated before the run

- The control name matches the bridge in number of words, form and, where possible, the relation of its own subquestion. It is
  not matched in topic, popularity, entity type or token length.
- One host per question, chosen by hash, and the sentence at its end. The result is about this cue in this position.
- Only the exact name is renamed. Aliases, surnames and pronouns stay, and other links of the chain are not edited.
- Renaming the later passage alone often changes its title too, and can make it contradict the others; rename_all does not
  measure that.
- A question the selector already missed cannot lose its exact set.
- The two-hop groups are small, whole-file groups are large (the review counts one of 281 questions), and all questions were
  scored before. The decoy contrast is observational.

## Budget

One Kaggle T4. **Estimated 45 to 75 minutes, not measured** (the review
estimates 46 to 64 minutes of scoring); 2.65 hours of quota remain. About 480,000 pair scores for the original condition and roughly the
same again for the four edits (guessed from the edits: only changed pairs are scored), so about 1 million, at the 350 to 480
passes per second seen in exp26 and earlier runs. Ceiling if nothing could be reused: 2.3 million passes, about 1.9 hours.

## How to run (after review and commit)

1. Smoke, about 5 minutes (estimate): in a copy, set `SMOKE = True`, change the kernel id, push. 49 questions, one seed, no
   decision. The parity gate is off in the smoke. Do not read its scores.
2. `kaggle kernels push -p .` from this folder.
3. `python exp37_kaggle.py --analyze <downloaded folder>` recomputes `results.json` from the saved files with numpy only.

Saved after every model and seed, so a crash keeps what was done: `raw.jsonl` (picks in order, per question, condition and
model), `run.json` (start, end, GPU, passes, versions, hashes, failures), `parity.json`. Also `allocation.json` (names, host,
passages and flags per question). Each iterative line of `raw.jsonl` also has `seen`, the truncation check above.

`python3 -B test_code.py REPO/experiments [--full]` checks the script without a GPU.

## What was tested without a GPU (2027-01-01)

Name matching and replacement on tricky cases (punctuation, parentheses, apostrophes, numbers, accents, backslashes); the choice
of link, host and control and every reason to drop a question; the number of passages changed by each condition on 2,240 invented
questions; the same 2,312 questions as exp36; decisions, Holm and false-positive rates on synthetic outcomes; the whole script,
full size, with tiny random models, its picks against a plain loop, a lost model, and the parity gate stopping the run. A planted selector that only counts shared
words is detected (injection 6.5 points, one shot 0.1, 18% of the gain kept). On that invented text, with its 100-word
vocabulary, renaming everywhere **raises** this selector by 2.2 points, so its break_chain mark comes out undefined under the
two-sided limit. A control name chosen to be absent from the text can remove chance word overlaps; how much this happens
with real text is not known. That checks the code, not the hypothesis.

The edits alone, with no model, were also run on the 1,000 **development** questions of MuSiQue distributed with HippoRAG, to see
real names: 950 usable, 49 without an exact match, 1 without a control; 37% with a decoy; 80% with a control of the same relation;
part of the bridge left in 35%. No rule depends on any score there. The `clean` and all-capitals rules came from reading them.

**Not tested:** a GPU, Kaggle, the real checkpoints, the real training file (its drop counts are unknown), speed, memory.

## Added analysis: the injection contrast at the first step

Declared after registration and before any score of the full run was read. (If any full-run score was read first, label it
"post hoc" instead.) It is not part of any registered mark, is not in the Holm family and changes no decision.

The registered primary is, for the iterative selector, exact set under inject_control minus exact set under inject_bridge.
Sel-Evidence's first step (top k, saved as `first_step`) uses the same weights with no earlier pick in the query. We also report
the primary minus the same contrast at that first step: mean of three seeds, 95% bootstrap interval over linked groups
(10,000 draws, seed 37) and two-sided group sign-flip p value (100,000), grouping among eligible questions and over the whole
file.

Reading: an interval above zero under both groupings says the bridge name misleads more once the earlier picks are in the
query, as name following predicts. Otherwise a supported primary may be the name attracting the selector whatever was picked,
and it is not written up as "the selector follows the name from the picked passage".

Also reported, per seed: the share of the exp25 questions whose first-step top-k set differs from exp26's `e_only_1pass`,
because the first step serves as a baseline and no registered check covers it.

Run, after downloading the results: `python exp37_extra_first_step.py RUN_FOLDER REPO/experiments` (numpy only).
