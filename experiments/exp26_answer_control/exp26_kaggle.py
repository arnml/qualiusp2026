"""Experiment 26: exp25's missing control, Sel-Evidence without the annotated answer. No training.

One Kaggle script. It fetches the repository at a pinned commit and reuses exp25's own selection, retrieval and
bootstrap code, its allocation and its saved rows. The rules are in PROTOCOL.md. Outputs, in
/kaggle/working/exp26_<pin>: raw.jsonl, results.json, run.json.
"""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PIN = "b5db3a6e5b2c361f4153e8b475d177d07e95ddb4"  # the exp25 report: script, allocation and rows
SEEDS = (0, 1, 2)
CHECKED = ("q_only", "e_bridge", "hop_e_only")  # scored again, compared with exp25
TOLERANCE = 0.005
CONDITIONS = ("e_only", "e_only_1pass", "e_bridge", "q_only", "e_iter")
LONG = 508  # a paragraph with more tokens than this cannot keep its whole text at 512
PRIMARY = ("e_bridge", "e_only")
CONTRASTS = (PRIMARY, ("e_iter", "e_only"), ("e_bridge", "e_iter"), ("e_only", "q_only"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(*args):
    subprocess.run(args, check=True)


def batches(lengths, paragraph_tokens, size):
    """Batches by length, each with one truncation mode that depends only on its own pairs, not on neighbours."""
    for mode, long in (("only_first", False), ("longest_first", True)):
        order = sorted((i for i, n in enumerate(paragraph_tokens) if (n > LONG) == long), key=lengths.__getitem__)
        for s in range(0, len(order), size):
            yield mode, order[s : s + size]


def records(x, rows, score_q, score_e):
    """The conditions of one seed, with per-pair truncation: outcomes and picks. x is the exp25 module."""
    empty = lambda r, t, p: []
    picks = dict(
        e_only=x.greedy(score_e, rows, empty),
        e_only_1pass=x.one_pass(score_e, rows),
        e_bridge=x.greedy(score_e, rows, lambda r, t, p: r["names"][t]),
        q_only=x.one_pass(score_q, rows),
        e_iter=x.greedy(score_e, rows, lambda r, t, p: [r["p"][j] for j in p]),
    )
    return dict({c: x.exact(rows, v) for c, v in picks.items()}, picks=picks)


def replay(x, rows, score_q, score_e):
    """What exp25 saved, scored again with exp25's own encoding."""
    return dict(
        q_only=x.exact(rows, x.one_pass(score_q, rows)),
        e_bridge=x.exact(rows, x.greedy(score_e, rows, lambda r, t, p: r["names"][t])),
        hop_e_only=x.per_hop(score_e, rows, lambda r, t: []),
    )


def parity(new, old):
    """Share of questions whose saved outcome differs, per condition and seed."""
    out = {}
    for c in CHECKED:
        saved = lambda s: old[s]["hop"]["e_only"] if c == "hop_e_only" else old[s][c]
        out[c] = []
        for s in SEEDS:
            assert len(new[s][c]) == len(saved(s))
            out[c].append(float(np.mean([a != b for a, b in zip(new[s][c], saved(s))])))
    return out


def analyze(x, new, again, old, group, broad, hops):
    """new, again, old: records(), replay() and the exp25 row, per seed; the rest is per question.

    A run that does not reproduce exp25 gets the parity figures and nothing else.
    """
    assert set(new) == set(again) == set(old) == set(SEEDS)
    group, broad, hops = np.asarray(group), np.asarray(broad), np.asarray(hops)
    check = parity(again, old)
    out = dict(parity=check, valid=all(v <= TOLERANCE for per_seed in check.values() for v in per_seed))
    if not out["valid"]:
        return dict(out, decision="void")
    values = {c: np.array([new[s][c] for s in SEEDS], float) for c in CONDITIONS}
    differ = lambda a, b: [int((a[i] != b[i]).sum()) for i in range(len(SEEDS))]
    out["differing_questions"] = {
        "e_only vs e_only_1pass": differ(values["e_only"], values["e_only_1pass"]),
        **{f"{c} vs exp25 encoding": differ(values[c], np.array([again[s][c] for s in SEEDS])) for c in ("q_only", "e_bridge")},
    }
    out.update(exact_set={}, contrasts={}, per_seed={})
    for name, mask in (("all", hops > 0), ("3hop", hops == 3), ("4hop", hops == 4)):
        if not mask.any():
            continue
        out["exact_set"][name] = {c: float(values[c].mean(0)[mask].mean()) for c in CONDITIONS}
        out["contrasts"][name] = {f"{a}-{b}": x.interval((values[a] - values[b]).mean(0)[mask], group[mask]) for a, b in CONTRASTS}
    for a, b in CONTRASTS:
        out["per_seed"][f"{a}-{b}"] = [float(v) for v in (values[a] - values[b]).mean(1)]
    out["groups_over_whole_file"] = {f"{a}-{b}": x.interval((values[a] - values[b]).mean(0), broad) for a, b in CONTRASTS}
    primary = out["contrasts"]["all"]["-".join(PRIMARY)]
    words = {"go on": "answer adds value", "inconclusive": "inconclusive", "stop": "gate withdrawn"}
    out["decision"] = words[x.decide(primary)]
    return out


def fetch(work):
    """The repository at PIN."""
    work.mkdir(exist_ok=True)
    if not (work / ".git").exists():
        run("git", "-C", str(work), "init", "-q")
    run("git", "-C", str(work), "fetch", "-q", "--depth=1", "https://github.com/arnml/qualiusp2026.git", PIN)
    run("git", "-C", str(work), "checkout", "-q", "FETCH_HEAD")
    return work / "experiments"


def main():
    run(sys.executable, "-m", "pip", "install", "-q", "transformers==5.24.1")  # as in exp19 and exp25
    import torch
    import transformers
    from safetensors.torch import load_file
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    assert torch.cuda.is_available(), "turn the GPU on"
    started = time.time()
    exp = fetch(Path("/tmp/exp26_" + PIN[:7]))
    sys.path[:0] = [str(exp / "exp25_oracle_bridge"), str(exp / "exp12_matched_control")]
    import exp25_kaggle as x
    from data import chain, encode, paragraphs_of

    found = list(Path("/kaggle/input").rglob("a1/model.safetensors"))
    assert len(found) == 1, found
    a1 = found[0].parent
    models = a1.parent / "models"
    assert sha(a1 / "model.safetensors") == x.A1_SHA
    out = Path("/kaggle/working") / ("exp26_" + PIN[:7])
    out.mkdir(exist_ok=True)

    saved = exp / "exp25_oracle_bridge/results"
    assert sha(saved / "raw.jsonl") == json.loads((saved / "run.json").read_bytes())["raw_sha256"]
    old = {z["seed"]: z for z in map(json.loads, (saved / "raw.jsonl").read_text().splitlines())}
    train = Path("/tmp") / x.TRAIN_NAME
    if not train.exists() or sha(train) != x.TRAIN_SHA:
        run("curl", "-fsSL", "--retry", "3", "-o", str(train), x.TRAIN_URL)
    assert sha(train) == x.TRAIN_SHA
    with train.open(encoding="utf8") as fh:
        everything = [json.loads(line) for line in fh]
    chosen = x.select(everything, exp)
    whole = {r["id"]: g for r, g in zip(everything, x.linked_groups(everything))}
    group = x.linked_groups(chosen)
    hops = [len(r["question_decomposition"]) for r in chosen]
    allocation = json.loads((saved / "allocation.json").read_bytes())
    assert [[r["id"], g] for r, g in zip(chosen, group)] == allocation, "not the exp25 questions and groups"
    rows = [dict(q=r["question"], p=paragraphs_of(r)[1],
                 chain=chain(r), names=x.bridges(r["question_decomposition"])) for r in chosen]

    hashes = json.loads((exp / "exp19_evidence_controls/results/run.json").read_bytes())["hashes"]
    tok = AutoTokenizer.from_pretrained(str(a1))
    model = AutoModelForSequenceClassification.from_pretrained(str(a1)).eval().cuda()

    def weights(tag):
        f = models / tag / "model" / "model.safetensors"
        assert sha(f) == hashes[tag], f
        return {k: v.float() for k, v in load_file(str(f)).items()}

    tokens = {}

    @torch.inference_mode()
    def score_with(state, pairs, legacy, batch=128):
        """legacy: exp25's scoring (one oversized paragraph changes the truncation of its whole batch)."""
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert not unexpected and all("position_ids" in k for k in missing)
        lengths = [len(q) + len(p) for q, p in pairs]
        for p in {p for _, p in pairs} - tokens.keys():
            tokens[p] = len(tok(p, add_special_tokens=False)["input_ids"])
        if legacy:
            order = sorted(range(len(pairs)), key=lengths.__getitem__)
            plan = ((None, order[s : s + batch]) for s in range(0, len(order), batch))
        else:
            plan = batches(lengths, [tokens[p] for _, p in pairs], batch)
        scores = np.full(len(pairs), np.nan)
        for mode, idx in plan:
            qs, ps = [pairs[i][0] for i in idx], [pairs[i][1] for i in idx]
            enc = encode(tok, qs, ps) if legacy else tok(qs, ps, truncation=mode, max_length=512, padding=True, return_tensors="pt")
            scores[idx] = model(**enc.to("cuda")).logits.float().view(-1).cpu().numpy()
        assert np.isfinite(scores).all()
        return scores

    new, again = {}, {}
    with (out / "raw.jsonl").open("w") as fh:
        for s in SEEDS:
            q, e = weights(f"question_only_s{s}"), weights(f"evidence_s{s}")
            again[s] = replay(x, rows, lambda p: score_with(q, p, True), lambda p: score_with(e, p, True))
            new[s] = records(x, rows, lambda p: score_with(q, p, False), lambda p: score_with(e, p, False))
            fh.write(json.dumps(dict(seed=s, replay=again[s], **new[s])) + "\n")
            fh.flush()
            print("scored seed", s, round(time.time() - started), "s", flush=True)
    print("paragraphs over the limit", sum(n > LONG for n in tokens.values()))
    results = analyze(x, new, again, old, group, [whole[r["id"]] for r in chosen], hops)
    (out / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    meta = dict(pin=PIN, versions=[sys.version.split()[0], torch.__version__, transformers.__version__, np.__version__],
                gpu=torch.cuda.get_device_name(0), start=started, end=time.time(), raw_sha256=sha(out / "raw.jsonl"),
                script_sha256=sha(__file__) if "__file__" in globals() and Path(__file__).exists() else None)
    (out / "run.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(results, indent=1))
    print("DECISION", results["decision"])


if __name__ == "__main__":
    main()
