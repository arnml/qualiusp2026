"""Measured costs and an ESTIMATE for a small dense retriever on MuSiQue.  python3 -I -B times.py REPO"""
import json, sys
from pathlib import Path
import numpy as np
E = Path(sys.argv[1]) / "experiments"; HERE = Path(__file__).resolve().parent; out = {}
a = json.load(open(E / "exp32_direct_lowrank/results/run_small.json"))["seconds"]; a.update(json.load(open(E / "exp32_direct_lowrank/results/run_electra.json"))["seconds"])
PAIRS, PASSES = 18101, 718 * (20 + 19 + 20) + 30     # one epoch; iterative two steps + one shot
print("seconds on one T4, FP32, batch 16. score = the seed-0 direct16 task, whose model was already fitted")
for m in ("tinybert", "minilm6", "minilm12", "electra"):
    q = np.mean([a[f"q {m} {s}"] for s in range(3)]); sc = a[f"run {m} 0 direct16"]; run = np.mean([a[f"run {m} {s} continued"] for s in range(3)])
    out[m] = dict(question_only_fit_and_score=q, fit_evidence=run - sc, score_718=sc, pairs_per_s=PAIRS / (run - sc), passes_per_s=PASSES / sc)
    print(f"  {m:9s} question-only fit {q:5.0f}  evidence fit {run - sc:5.0f}  scoring 718 questions {sc:4.0f}  -> {PAIRS/(run-sc):5.0f} pairs/s trained, {PASSES/sc:5.0f} passes/s scored")
for f in ("exp25_oracle_bridge/results/run.json", "exp26_answer_control/results/run.json", "exp27_null_residual/results/run.json", "exp31_retained_gain/results/run_small.json", "exp31_retained_gain/results/run_electra.json", "exp32_direct_lowrank/results/run_small.json", "exp32_direct_lowrank/results/run_electra.json"):
    r = json.load(open(E / f)); out[f] = (r["end"] - r["start"]) / 3600; print(f"  {out[f]:.2f} h  {f}")
# ---- ESTIMATE. Assumptions, not measurements:
TOK = 127        # tokens per paragraph: 2,535 per question / 20 (exp08)
PAIR = 240       # mean tokens of an evidence pair (question 20 + paragraph 127 + about 0.7 earlier paragraphs)
H = {2: 14376, 3: 4387, 4: 1175}  # MuSiQue-Ans train by hops (from the dataset paper, from memory; total 19,938)
Q = sum(H.values()); states = sum(h * n for h, n in H.items()); prefix = sum(n * h * (h - 1) / 2 for h, n in H.items())
query = states * 20 + prefix * TOK
shared, naive = Q * 20 * TOK + query, states * 20 * TOK + query     # 20 paragraphs encoded once per question / again at every hop
print(f"ESTIMATE: {Q} questions, {states} states; {shared/1e6:.0f}M tokens per epoch with paragraphs shared across hops, {naive/1e6:.0f}M without")
for name, m in (("e5-small (speed of MiniLM-L12: same layers and width)", "minilm12"), ("e5-base (speed of ELECTRA-base: same layers and width)", "electra")):
    sp = out[m]["pairs_per_s"] * PAIR; ev = out[m]["passes_per_s"] * 195
    o = dict(epoch_h_fp32=shared / sp / 3600, epoch_h_fp16=shared / sp / 7200, epoch_h_fp32_naive=naive / sp / 3600, eval_dev_min=(2417 * 20 * TOK + 2417 * 2.65 * 200) / ev / 60, thousand_questions_min=shared / Q * 1000 / sp / 60)
    one = [o["epoch_h_fp16"], o["epoch_h_fp32"]]
    o["one_arm_3_seeds_plus_rate_search_h"] = [round(v * 4 + .5, 1) for v in one]     # 5 rates on 20% of the data = 1 epoch; 0.5 h scoring
    o["three_arms_3_seeds_plus_rate_search_h"] = [round(v * 12 + 1.5, 1) for v in one]
    out[name] = o; print(" ", name); [print("     ", k, np.round(v, 1)) for k, v in o.items()]
(HERE / "times.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
