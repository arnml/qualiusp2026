"""How many natural reversals does MuSiQue hold? Counting only, no model. python count_reversals.py

A reversal keeps the query and two candidate paragraphs fixed and changes only the earlier passage, so that the other
candidate becomes correct.
full question  two questions with the same text and different supporting chains
subquestion    two decomposition steps with the same subquestion (e.g. "#1 >> spouse"), one reference to an earlier step,
               and different bridge entities, answers and supporting paragraphs. The query is the subquestion, not the question
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REF = re.compile(r"#(\d+)")


def norm(s):
    return " ".join(w for w in re.findall(r"\w+", s.lower()) if w not in ("a", "an", "the"))


def read(name):
    """only what the count needs, one line at a time"""
    with open(EXP / "exp08_musique/data" / f"musique_ans_v1.0_{name}.jsonl", encoding="utf8") as fh:
        for line in fh:
            r = json.loads(line)
            text = {p["idx"]: (p["title"].strip(), p["paragraph_text"].strip()) for p in r["paragraphs"]}
            yield r["id"], r["question"], [(d["question"], d["answer"], text[d["paragraph_support_idx"]]) for d in r["question_decomposition"]]


def count(rows):
    by_question, by_template, later = defaultdict(set), defaultdict(list), 0
    for _, question, steps in rows:
        by_question[norm(question)].add(tuple(p for _, _, p in steps))
        for t, (sub, answer, para) in enumerate(steps):
            refs = REF.findall(sub)
            if len(refs) != 1 or not 0 < int(refs[0]) <= t:  # a few subquestions hold "#" as plain text
                continue
            later += 1
            _, bridge, before = steps[int(refs[0]) - 1]
            by_template[norm(REF.sub(" bridgeref ", sub))].append(dict(sub=REF.sub("#", sub), bridge=norm(bridge), answer=norm(answer), para=para, before=before))
    pairs, used, named, templates = [], 0, 0, 0
    for _, items in sorted(by_template.items()):
        # one instance per bridge, then greedy disjoint pairs whose answers, paragraphs and prefixes all differ
        pool = list({z["bridge"]: z for z in items}.values())
        found = 0
        while len(pool) > 1:
            a = pool.pop()
            for i, b in enumerate(pool):
                text = [norm(" ".join(z["para"])) for z in (a, b)]
                if (a["answer"] != b["answer"] and a["para"] != b["para"] and a["before"] != b["before"]
                        and f" {a['bridge']} " not in f" {text[1]} " and f" {b['bridge']} " not in f" {text[0]} "):
                    pool.pop(i)
                    pairs.append((a, b))
                    found += 1
                    break
        templates += found > 0
    for a, b in pairs:
        named += all(f" {z['bridge']} " in f" {norm(' '.join(z['para']))} " for z in (a, b))
        used += 2
    return dict(questions=len(rows), full_question_reversals=sum(len(v) > 1 for v in by_question.values()),
                later_steps_one_reference=later, subquestion_pairs=len(pairs), templates_with_a_pair=templates,
                steps_in_pairs=used, pairs_where_both_paragraphs_name_their_bridge=named), pairs


def main():
    pool = list(read("train"))
    dev = list(read("dev"))
    split = json.loads((EXP / "exp12_matched_control/split_ids.json").read_bytes())["train"]
    fitted = [split[i] for i in sorted(np.random.default_rng(9).permutation(len(split))[:1000])]  # as in exp12 train.py
    test19 = {i for i, _ in json.loads((EXP / "exp19_evidence_controls/allocation.json").read_bytes())["test"]}
    by_id = {r[0]: r for r in pool}
    sets = {"fitted 1000 training questions": [by_id[i] for i in fitted], "all training questions": pool,
            "all dev questions": dev, "exp19 test questions": [by_id[i] for i in sorted(test19)]}
    for name, rows in sets.items():
        res, _ = count(rows)
        print(name, json.dumps(res))
    _, pairs = count(pool)
    for k in sorted(np.random.default_rng(0).choice(len(pairs), 12, replace=False)):
        a, b = pairs[k]
        print("example:", a["sub"], "|", a["bridge"], "->", a["answer"], "|", b["bridge"], "->", b["answer"])


if __name__ == "__main__":
    main()
