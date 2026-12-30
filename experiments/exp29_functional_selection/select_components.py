"""Choose a fixed number of singular directions per matrix using calibration gradients."""
import numpy as np
import torch

from design import ARMS, CONDITIONS

LIMIT = 16


def decompose(question, evidence):
    basis = {}
    for name in sorted(question):
        delta = evidence[name] - question[name]
        if delta.ndim == 2 and min(delta.shape) > 2:
            assert min(delta.shape) >= LIMIT
            left, values, right = torch.linalg.svd(delta, full_matrices=False)
            basis[name] = (left[:, :LIMIT].clone(), values[:LIMIT].clone(), right[:LIMIT].clone())
    return basis


def graft(question, evidence, basis, indices, match=None):
    state = dict(evidence)
    for name, (left, values, right) in basis.items():
        slots = indices[name]
        weights = values[slots].clone()
        if match is not None:
            assert slots == [0, 1]
            weights[1] = values[match[name][1]]
        state[name] = question[name] + (left[:, slots] * weights) @ right[slots, :]
    return state


def predicted_gain(gradient, triple):
    left, values, right = triple
    return -values * ((left.T @ gradient) * right).sum(dim=1)


def calibration_gains(model, basis, calibration, encode):
    """One listwise loss per question, gradients accumulated at a fixed anchor."""
    parameters = dict(model.named_parameters())
    for name, parameter in parameters.items():
        parameter.requires_grad_(name in basis)
    scores = {}
    for condition in CONDITIONS:
        model.zero_grad(set_to_none=True)
        for inputs, pool, target in calibration:
            pairs = [(inputs[condition], paragraph) for paragraph in pool]
            logits = model(**encode(pairs)).logits.flatten()
            loss = torch.logsumexp(logits, dim=0) - logits[target]
            (loss / len(calibration)).backward()
        scores[condition] = {}
        for name, triple in basis.items():
            gradient = parameters[name].grad.cpu()
            gain = predicted_gain(gradient, triple)
            assert torch.isfinite(gain).all()
            scores[condition][name] = gain.tolist()
    model.zero_grad(set_to_none=True)
    return scores


def select(basis, scores, rank, seed):
    anchor = rank // 2
    rng = np.random.default_rng(2900 + 10 * seed + rank)
    choices = {arm: {} for arm in ARMS}
    for name in sorted(basis):
        correct, wrong, empty = [np.asarray(scores[key][name]) for key in CONDITIONS]
        utility = correct + 0.5 * np.minimum(wrong, 0) + 0.5 * np.minimum(empty, 0)
        candidates = np.arange(anchor, LIMIT)
        chosen = {
            "svd": candidates[:anchor],
            "correct_only": candidates[np.argsort(-correct[anchor:], kind="stable")[:anchor]],
            "functional": candidates[np.argsort(-utility[anchor:], kind="stable")[:anchor]],
            "random": rng.choice(candidates, size=anchor, replace=False),
        }
        for arm, indices in chosen.items():
            choices[arm][name] = list(range(anchor)) + sorted(indices.tolist())
    return choices


def diagnostics(basis, choices, rank):
    out = {}
    for arm, slots in choices.items():
        energy = {name: float(basis[name][1][indices].square().sum()) for name, indices in slots.items()}
        shared = {name: len(set(indices) & set(choices["functional"][name])) for name, indices in slots.items()}
        out[arm] = dict(energy=energy, total_energy=sum(energy.values()),
                        shared_slots=sum(shared.values()), changed_matrices=sum(n < rank for n in shared.values()))
    return out
