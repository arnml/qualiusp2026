"""Colab T4 scoring. Resume from complete arms of the same pinned run."""
import json
import os
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from design import ARMS, CONDITIONS, EXP, RANKS, SEEDS, datasets, sha, split_hash
from evaluate import tagged
from exp25_kaggle import A1_SHA
from select_components import calibration_gains, decompose, diagnostics, graft, select


def save(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, allow_nan=False) + "\n", encoding="utf8", newline="\n")
    os.replace(tmp, path)


def encoder(tokenizer, device):
    @lru_cache(maxsize=24000)
    def mode(passage):
        length = len(tokenizer(passage, add_special_tokens=False)["input_ids"])
        return "longest_first" if length > 500 else "only_first"

    def encode(pairs):
        items = [tokenizer(q, p, truncation=mode(p), max_length=512) for q, p in pairs]
        return tokenizer.pad(items, return_tensors="pt").to(device)

    return encode


@torch.inference_mode()
def accuracy_rows(model, encode, rows, condition):
    pairs = [(inputs[condition], p) for inputs, pool, _ in rows for p in pool]
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
    scores = np.empty(len(pairs))
    for start in range(0, len(order), 96):
        idx = order[start:start + 96]
        scores[idx] = model(**encode([pairs[i] for i in idx])).logits.flatten().cpu().numpy()
    assert np.isfinite(scores).all()
    hits = []
    offset = 0
    for _, pool, target in rows:
        hits.append(int(scores[offset:offset + len(pool)].argmax() == target))
        offset += len(pool)
    return hits


def load(model, state):
    missing, extra = model.load_state_dict(state, strict=False)
    assert not extra and all("position_ids" in key for key in missing)
    model.eval()


def main():
    out = Path(os.environ["OUT"])
    calibration, evaluation = datasets(os.environ["TRAIN"])
    a1 = Path(os.environ["A1_DIR"])
    assert sha(a1 / "model.safetensors") == A1_SHA
    hashes = json.loads((EXP / "exp19_evidence_controls/results/run.json").read_bytes())["hashes"]
    gpu = torch.cuda.get_device_name(0)
    assert "T4" in gpu
    signature = dict(pin=os.environ["PIN"], split=split_hash(), gpu=gpu, hashes=hashes,
                     versions=[torch.__version__, transformers.__version__, np.__version__])
    manifest = out / "run.json"
    if manifest.exists():
        assert json.loads(manifest.read_bytes()) == signature
    else:
        save(manifest, signature)
    model = AutoModelForSequenceClassification.from_pretrained(a1).to("cuda").eval()
    encode = encoder(AutoTokenizer.from_pretrained(a1), "cuda")

    def checkpoint(tag):
        path = Path(os.environ["MODELS_DIR"]) / tag / "model/model.safetensors"
        assert sha(path) == hashes[tag], tag
        return tagged(tag)

    def evaluate_arm(seed, arm, state):
        path = out / f"{seed}_{arm}.json"
        if path.exists():
            record = json.loads(path.read_bytes())
            assert record["run"] == signature and record["arm"] == arm and record["seed"] == seed
            return
        load(model, state)
        results = {key: accuracy_rows(model, encode, evaluation, key) for key in CONDITIONS}
        save(path, dict(run=signature, seed=seed, arm=arm, hits=results))
        print("Completed", seed, arm, time.strftime("%H:%M:%S"), flush=True)

    for seed in SEEDS:
        question = checkpoint(f"question_only_s{seed}")
        evidence = checkpoint(f"evidence_s{seed}")
        basis = decompose(question, evidence)
        for rank in RANKS:
            path = out / f"selection_{seed}_{rank}.json"
            if path.exists():
                saved = json.loads(path.read_bytes())
                assert saved["run"] == signature and saved["rank"] == rank and saved["seed"] == seed
                choices = saved["indices"]
            else:
                anchor = {name: list(range(rank // 2)) for name in basis}
                load(model, graft(question, evidence, basis, anchor))
                gains = calibration_gains(model, basis, calibration, encode)
                choices = select(basis, gains, rank, seed)
                count = sum(rank * sum(question[name].shape) if name in basis else tensor.numel()
                            for name, tensor in question.items())
                save(path, dict(run=signature, seed=seed, rank=rank, indices=choices, gains=gains,
                                parameters=count, diagnostics=diagnostics(basis, choices, rank)))
            for arm in ARMS:
                state = graft(question, evidence, basis, choices[arm])
                evaluate_arm(seed, f"{arm}_{rank}", state)
            if rank == 2:
                state = graft(question, evidence, basis, choices["svd"], match=choices["functional"])
                evaluate_arm(seed, "matched_2", state)
        evaluate_arm(seed, "question", question)
        evaluate_arm(seed, "evidence", evidence)


if __name__ == "__main__":
    main()
