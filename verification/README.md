# Independent verification

From the root of a public clone, run

    uv run --project experiments/exp17_hotpot_audit --frozen python verification/verify.py

The first run installs NumPy. The script reads committed per-question hit vectors and manifests. It recomputes the original paired recovery estimates and bootstrap intervals (12, 16), exact paired tests (12, 13) and the retrospective HotpotQA analysis (17). It checks the known pool overlap, the new exclusions, bibliography copies, citation keys, labels and relative links in the main guides. No private Drive files, model weights, API calls or local TeX build are involved. These checks validate stored predictions and their aggregation. They cannot verify how the predictions were generated.

## Full reproduction

Run training and scoring in a separate checkout with independent output directories. The original exp16 analysis requires the four raw evaluation JSONL files in RESULTS_DIR and the pinned parquet files in DATA_DIR. The compact hit vectors do not reconstruct rankings. For exp14 decompress the saved rankings into a scratch directory, copy model_sha.json and point RESULTS_DIR there. For exp15 use generate_f1.py --report with stored answers. Both need the original MuSiQue data under exp08. Preserve historical results and record any differences in a separate report.

The exp17 environment is for analysis. The pinned Colab notebook supplies the GPU stack and imports exp16 training and ranking scripts from its pinned commit. It requires access to the original A1 checkpoint and writes separate results to Drive.
