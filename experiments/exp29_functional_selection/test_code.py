"""Synthetic checks only. Never opens a checkpoint or an evaluation question."""
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

from analyze import analyze, decision
from design import ARMS, CONDITIONS, RANKS, SPLIT, example
from score import accuracy_rows, encoder, load
from select_components import calibration_gains, decompose, graft, predicted_gain, select


def check_decisions():
    def contrast(mean, lower, upper):
        return dict(mean=mean, ci=[lower, upper], by_seed=[mean] * 3)

    keep = contrast(0, -0.02, 0.02)
    test = dict(correct=contrast(0.04, 0.01, 0.07), wrong=keep, empty=keep)
    assert decision(test) == "advance"
    assert decision(dict(test, wrong=contrast(0, -0.03, 0.03))) == "inconclusive"
    assert decision(dict(test, correct=keep)) == "stop"
    assert decision(dict(test, empty=contrast(-0.05, -0.06, -0.04))) == "stop"
    split = json.loads(SPLIT.read_bytes())
    names = [f"{arm}_{r}" for arm in ARMS for r in RANKS] + ["matched_2", "question", "evidence"]
    raw = {name: {k: np.zeros((3, len(split["evaluation"]))) for k in CONDITIONS} for name in names}
    raw["functional_2"]["correct"][:] = 1
    result = analyze(raw, split)
    assert result["decision"] == "advance" and result["positive_interactions"] and result["retain_penalties"]
    assert sum(result["group_sizes"].values()) == 237


def check_selection():
    base = {"w": torch.zeros(20, 20), "bias": torch.zeros(20)}
    full = {"w": torch.diag(torch.arange(20, 0, -1).float()), "bias": torch.ones(20)}
    basis = decompose(base, full)
    assert predicted_gain(-torch.eye(20), basis["w"]).tolist() == list(range(20, 4, -1))
    scores = {k: {"w": np.zeros(16)} for k in CONDITIONS}
    scores["correct"]["w"][2:4] = [3, 2]
    scores["wrong"]["w"][2] = -4
    choices = select(basis, scores, 2, 0)
    assert choices["correct_only"]["w"] == [0, 2]
    assert choices["functional"]["w"] == [0, 3]
    assert choices["svd"]["w"] == [0, 1]
    state = graft(base, full, basis, choices["functional"])
    matched = graft(base, full, basis, choices["svd"], choices["functional"])
    assert state["w"].norm() == matched["w"].norm() and torch.equal(state["bias"], full["bias"])
    assert torch.linalg.matrix_rank(state["w"]) == 2


def check_scoring():
    torch.manual_seed(29)
    row = dict(id="synthetic", question="who", paragraphs=[
        dict(idx=i, title=str(i), paragraph_text="text") for i in range(20)],
        question_decomposition=[dict(paragraph_support_idx=i) for i in (3, 7, 17)])
    inputs, pool, target = example(row)
    assert len(pool) == 16 and pool[target] == "17. text"
    for key in ("wrong", "correct"):
        prefix = inputs[key].split(" [SEP] ")[1:]
        assert len(prefix) == 2 and set(prefix).isdisjoint(pool)
    with tempfile.TemporaryDirectory() as directory:
        vocab = Path(directory) / "vocab.txt"
        vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "text", "who", ".",
                                     *map(str, range(20))]), encoding="utf8")
        tokenizer = BertTokenizer.from_pretrained(directory)
        encode = encoder(tokenizer, "cpu")
        assert encode([("who", "text " * 530)])["input_ids"].shape[1] == 512
        model = BertForSequenceClassification(BertConfig(vocab_size=len(tokenizer), hidden_size=16,
            intermediate_size=32, num_attention_heads=2, num_hidden_layers=1, num_labels=1))
        base = {k: v.clone() for k, v in model.state_dict().items() if v.is_floating_point()}
        full = {k: v + 0.01 * torch.randn_like(v) for k, v in base.items()}
        basis = decompose(base, full)
        load(model, graft(base, full, basis, {k: [0] for k in basis}))
        rows = [(inputs, pool, target)]
        scores = calibration_gains(model, basis, rows, encode)
        choices = select(basis, scores, 4, 1)
        load(model, graft(base, full, basis, choices["functional"]))
        assert accuracy_rows(model, encode, rows, "correct") in ([0], [1])


if __name__ == "__main__":
    check_decisions()
    check_selection()
    check_scoring()
    print("Synthetic checks passed")
