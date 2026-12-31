"""PROTOCOL.md: repair after a wrong later pick. uv run python check.py"""
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
MODEL = EXP / "exp09_iterative_rerank/models/m1_iter/model"
RANKS = EXP / "exp10_adaptive_iterative/results"
SPLITS = {"holdout": "train", "test": "dev"}


def query(question, selected):
    """exp09/data.py: question + selected paragraphs, most recent first."""
    return " [SEP] ".join([question, *reversed(selected)])


def is_case(order, gold):
    k = len(gold)
    return order[0] in gold and set(order[:k]) != gold and not gold <= set(order[: k + 1])


def repair(score, order, gold):
    """score(prefix, candidates) -> scores. Drop the first wrong pick, then pick greedily until k are held."""
    k = len(gold)
    m = next(i for i in range(k) if order[i] not in gold)
    rest = [c for c in sorted(order) if c not in order[:m]]
    s = score(order[:m], rest)
    ranked = [c for _, c in sorted(zip(s, rest), key=lambda z: -z[0])]
    same = ranked[0] == order[m]
    rest.remove(order[m])
    held, first = list(order[:m]), None
    while len(held) < k:
        s = score(held, rest)
        best = sorted(zip(s, rest), key=lambda z: -z[0])[0][1]
        first = best if first is None else first
        held.append(best)
        rest.remove(best)
    return {"dropped": order[m], "same_pick": same, "recovered": set(held) == gold, "first_new_ok": first in gold}


def pairs(score, order, gold):
    """Leave-one-out score of each of the k picks; (share of wrong<correct pairs, scores, wrong labels)."""
    picks = order[: len(gold)]
    s = [score([q for q in picks if q != p], [p])[0] for p in picks]
    wrong = [p not in gold for p in picks]
    share = [1.0 if a < b else 0.5 if a == b else 0.0
             for a, w in zip(s, wrong) if w for b, v in zip(s, wrong) if not v]
    return float(np.mean(share)) if share else None, s, wrong


def position_auc(wrong):
    """The same share for a score that only knows the pick position: a later pick is worse."""
    share = [1.0 if i > j else 0.0 for i, w in enumerate(wrong) if w for j, v in enumerate(wrong) if not v]
    return float(np.mean(share)) if share else None


def interval(values, rng):
    values = np.asarray(values, float)
    means = values[rng.integers(0, len(values), (10000, len(values)))].mean(1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def summarize(rows):
    """rows: every question with k in (2, 3); non-cases have only split and k."""
    rng = np.random.default_rng(34)
    cases = [r for r in rows if "recovered" in r]
    agree = float(np.mean([r["same_pick"] for r in cases]))
    if agree < 0.99:
        return {"check_same_pick": agree, "decision": "check failed: read nothing"}
    out = {"check_same_pick": agree}
    for label, keep in (("all", lambda r: True), ("2hop", lambda r: r["k"] == 2), ("3hop", lambda r: r["k"] == 3),
                        ("holdout", lambda r: r["split"] == "holdout"), ("test", lambda r: r["split"] == "test")):
        sel = [r for r in rows if keep(r)]
        cases = [r for r in sel if "recovered" in r]
        spot = [r for r in sel if r.get("auc") is not None]
        rec = [r.get("recovered", False) for r in sel]
        named = [r.get("recovered", False) and r["picks"][int(np.argmin(r["loo"]))] == r["dropped"] for r in sel]
        wrong = [x for r in spot for x, w in zip(r["loo"], r["wrong"]) if w]
        right = np.sort([x for r in spot for x, w in zip(r["loo"], r["wrong"]) if not w])
        pooled = np.mean([(len(right) - np.searchsorted(right, x, "right")
                           + 0.5 * (np.searchsorted(right, x, "right") - np.searchsorted(right, x, "left")))
                          / len(right) for x in wrong])
        out[label] = dict(
            n=len(sel), cases=len(cases), case_share=len(cases) / len(sel),
            recovered_of_all=float(np.mean(rec)), recovered_ci=interval(rec, rng),
            recovered_of_all_score_names_the_drop=float(np.mean(named)),
            first_new_ok_of_cases=float(np.mean([r["first_new_ok"] for r in cases])),
            spot_questions=len(spot), auc=float(np.mean([r["auc"] for r in spot])),
            auc_ci=interval([r["auc"] for r in spot], rng), auc_pooled=float(pooled),
            auc_position_only=float(np.mean([position_auc(r["wrong"]) for r in spot])),
        )
    parts = (out["all"], out["test"])
    out["decision"] = dict(
        repair=all(p["recovered_of_all"] >= 0.05 for p in parts),
        spotting=all(p["auc"] >= 0.75 and p["auc"] > p["auc_position_only"] for p in parts),
    )
    return out


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(str(MODEL))
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL)).eval()
    data = {}
    for src in set(SPLITS.values()):
        with open(EXP / f"exp08_musique/data/musique_ans_v1.0_{src}.jsonl", encoding="utf8") as fh:
            data[src] = {r["id"]: r for r in map(json.loads, fh)}
    rows = []
    for split, src in SPLITS.items():
        for line in (RANKS / f"rank_M1-iter_{split}.jsonl").read_text(encoding="utf8").splitlines():
            saved = json.loads(line)
            r = data[src][saved["id"]]
            ps = sorted(r["paragraphs"], key=lambda p: p["idx"])
            paras = [f"{p['title'].strip()}. {p['paragraph_text'].strip()}" for p in ps]
            pos = {p["idx"]: i for i, p in enumerate(ps)}
            gold = {pos[d["paragraph_support_idx"]] for d in r["question_decomposition"]}
            if len(gold) not in (2, 3):
                continue
            row = {"id": saved["id"], "split": split, "k": len(gold)}
            order = saved["order"]
            if set(order[: len(gold)]) != gold:
                def score(prefix, cands):
                    q = query(r["question"], [paras[i] for i in prefix])
                    batch = [paras[c] for c in cands]
                    try:
                        enc = tok([q] * len(batch), batch, truncation="only_first", max_length=512, padding=True,
                                  return_tensors="pt")
                    except Exception:  # noqa: BLE001 - a paragraph alone exceeds max_length
                        enc = tok([q] * len(batch), batch, truncation="longest_first", max_length=512, padding=True,
                                  return_tensors="pt")
                    return model(**enc).logits.squeeze(-1).reshape(-1).tolist()

                row["picks"] = order[: len(gold)]
                row["auc"], row["loo"], row["wrong"] = pairs(score, order, gold)
                if is_case(order, gold):
                    row.update(repair(score, order, gold))
            rows.append(row)
        print(split, "done", len(rows), flush=True)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/cases.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), newline="\n")
    out = summarize(rows)
    (HERE / "results/results.json").write_text(json.dumps(out, indent=1) + "\n", newline="\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
