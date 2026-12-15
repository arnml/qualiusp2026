# Independent verification

From the root of a public clone, run

    uv run --project experiments/exp17_hotpot_audit --frozen python verification/verify.py

The first run installs NumPy. The script reads committed per-question hit vectors and manifests. It recomputes the original paired recovery estimates and bootstrap intervals (12, 16), exact paired tests (12, 13) the frozen baselines from archived paired contrasts (07), and both the retrospective HotpotQA analysis and the registered verdict on 700 new questions (17). It checks the known pool overlap, the new exclusions, bibliography copies, citation keys, labels and relative links in the main guides. No private Drive files, model weights, API calls or local TeX build are involved. These checks validate stored predictions and their aggregation. They cannot verify how the predictions were generated.

## Full reproduction

Run training and scoring in a separate checkout with independent output directories. The original exp16 analysis requires the four raw evaluation JSONL files in RESULTS_DIR and the pinned parquet files in DATA_DIR. The compact hit vectors do not reconstruct rankings. For exp14 decompress the saved rankings into a scratch directory, copy model_sha.json and point RESULTS_DIR there. For exp15 use generate_f1.py --report with stored answers. Both need the original MuSiQue data under exp08. Preserve historical results and record any differences in a separate report.

The exp17 environment is for analysis. The pinned Colab notebook supplies the GPU stack and imports exp16 training and ranking scripts from its pinned commit. It requires access to the original A1 checkpoint and writes separate results to Drive.

## Audit from the original dataset

Download the [pinned validation parquet](https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/1908d6afbbead072334abe2965f91bd2709910ab/distractor/validation-00000-of-00001.parquet). Run from the root with its local path. This optional check uses the exp16 environment for PyArrow, verifies the file hash and reads only identifiers. It reconstructs both samplers and checks all exclusions and their order.

    uv run --project experiments/exp16_rank2_replication --frozen python verification/hotpot.py PATH_TO_PARQUET

The historical exp16 analysis on main now warns about the additional pool and checks the known overlap explicitly. Its pinned notebook still uses the original historical code. New work must exclude the programmatically sampled pool as well as the original split files.

## Reproduction record, 15 December 2026

The table distinguishes a fresh fit from a calculation using saved outputs. Historical artifacts were preserved. Local analyses used the separate experiment environments, cached data and scratch output directories. The public check above covers a subset of these steps.

| Experiment | What was checked | Outcome |
|---|---|---|
| 01–02 | Recomputed pilot and selection scores and regenerated the answer summary from saved responses | Selections and summaries matched |
| 03 | Diagnostic probe | [CPU replay](../experiments/exp03_weight_edit/results/replay_20261215.json) matched A0 (AUC 0.82459, both supports in top three on 58%). Layer statistics varied, including a change in sign for the near-zero embedding correlation. Fitted probe top-three counts differed by up to two of 300 questions |
| 04 | Recomputed three matched-compute McNemar tests from archived discordant counts | Matched |
| 05 | Recomputed failure analysis from the cached pool | Matched |
| 06 | Recomputed rank-4 token recovery from saved scores | 80.42% |
| 07 | Refit the pair scorer twice with the original and corrected reporting code | [Only the baseline rows changed between refits](../experiments/exp07_chain_selector/README.md). Full-policy estimates differed slightly from the historical fit |
| 08 | Refit adaptive selection | Only [validation loss](../experiments/exp08_musique/results/replay_20261215.json) changed (0.43714 to 0.43514). Reported test results matched |
| 09–11 | Replayed the analyses and stopping policy using cached inputs | Result JSON matched |
| 12–13 | Recomputed the matched comparison, recovery and pooled four-hop contrast | Recovery 86.76%, four-hop difference +0.0548 |
| 14 | Refit the router from archived rankings | Matched the documented scikit-learn 1.9.1 rerun (+0.023 at 40 passes). The original gave +0.027 at 40.8 |
| 15 | Regenerated the reader report from stored answers | Matched, F1 difference +0.0759 on 488 questions |
| 16 | Recomputed recovery and reconstructed the prior validation samples from the pinned parquet | Numerical results matched. The earlier pool overlapped 202 tuning and 665 test IDs |
| 17 | Refit all three HotpotQA models on a Colab T4 and scored the new allocation. Recomputed statistics locally from saved hits | [Registered test passed](../experiments/exp17_hotpot_audit/README.md) |
| 18 | Refit matched pair, rebuild token hashes, score five prefix conditions and two greedy steps. Independently verify 10,311 choices against the compact bits | [Primary passed](../experiments/exp18_semantic_conditioning/README.md), preservation unresolved |

The public check also verifies exp18 allocation and recomputes the registered decision and diagnostic intervals. The raw-choice check requires the three saved arrays on Drive.

No external reader calls were repeated. These checks do not establish training-seed stability. The controls and seed repetitions in Chapter 6 remain proposed studies.
