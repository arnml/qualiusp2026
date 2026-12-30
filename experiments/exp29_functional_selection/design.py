"""Fixed MuSiQue allocation and matched final-step candidate sets. No model imports."""
import hashlib
import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "exp12_matched_control"))
sys.path.insert(0, str(EXP / "exp25_oracle_bridge"))
from data import chain, paragraphs_of, query
from exp25_kaggle import linked_groups, TRAIN_SHA

SEEDS = (0, 1, 2)
RANKS = (2, 4)
CONDITIONS = ("correct", "wrong", "empty")
ARMS = ("svd", "correct_only", "functional", "random")
SPLIT = Path(__file__).with_name("allocation.json")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def split_hash():
    return hashlib.sha256(SPLIT.read_text(encoding="utf8").encode()).hexdigest()


def digest(value):
    return hashlib.sha256(("exp29:" + value).encode()).hexdigest()


def allocate(path):
    assert sha(path) == TRAIN_SHA
    with open(path, encoding="utf8") as stream:
        rows = [{"id": r["id"], "question_decomposition": r["question_decomposition"]}
                for r in map(json.loads, stream)]
    whole = {r["id"]: g for r, g in zip(rows, linked_groups(rows))}

    def test(folder):
        return json.loads((EXP / folder / "allocation.json").read_bytes())["test"]

    evaluation, groups = zip(*test("exp21_benefit_by_rank"))
    blocked = {whole[qid] for qid in evaluation}
    ids = [qid for qid, _ in test("exp19_evidence_controls") if whole[qid] not in blocked]
    calibration = []
    for hop in ("2hop", "3hop"):
        calibration.extend(sorted((qid for qid in ids if qid.startswith(hop)), key=digest)[:64])
    assert len(set(calibration)) == len(calibration) == 128
    assert len(set(evaluation)) == len(evaluation) == 870
    assert set(groups) == set(range(293))
    assert set(calibration).isdisjoint(evaluation)
    assert len(blocked) == 237
    return dict(calibration=calibration, evaluation=list(evaluation), groups=[whole[q] for q in evaluation])


def example(row):
    paragraphs = paragraphs_of(row)[1]
    supports = chain(row)
    assert len(paragraphs) == 20 and len(set(supports)) == len(supports)
    earlier = supports[:-1]
    distractors = [i for i in range(20) if i not in supports]
    distractors.sort(key=lambda i: digest(f"{row['id']}:{i}"))
    wrong = distractors[:len(earlier)]
    pool = [i for i in range(20) if i not in earlier and i not in wrong]
    inputs = {condition: query(row["question"], [paragraphs[i] for i in prefix])
              for condition, prefix in zip(CONDITIONS, (earlier, wrong, []))}
    return inputs, [paragraphs[i] for i in pool], pool.index(supports[-1])


def datasets(path):
    split = allocate(path)
    assert split == json.loads(SPLIT.read_bytes())
    calibration, evaluation = split["calibration"], split["evaluation"]
    wanted = set(calibration + evaluation)
    with open(path, encoding="utf8") as stream:
        rows = {r["id"]: r for r in map(json.loads, stream) if r["id"] in wanted}

    def atoms(ids):
        return {step["id"] for qid in ids for step in rows[qid]["question_decomposition"]}

    assert atoms(calibration).isdisjoint(atoms(evaluation))
    return [[example(rows[qid]) for qid in ids] for ids in (calibration, evaluation)]


if __name__ == "__main__":
    SPLIT.write_text(json.dumps(allocate(sys.argv[1]), indent=1) + "\n", newline="\n")
    calibration, evaluation = datasets(sys.argv[1])
    print("Disjoint questions and subquestions:", len(calibration), len(evaluation))
