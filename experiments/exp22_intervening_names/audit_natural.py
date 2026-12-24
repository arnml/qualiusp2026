"""How often do the test verbs, phrases and constructions occur in the natural training pairs? python audit_natural.py > natural_audit.txt

Counts the 20 passages and the question of each of the 1,000 MuSiQue questions that both arms train on.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp12_matched_control"))
from cases import TEST, parse  # noqa: E402

ids = json.loads((HERE.parent / "exp12_matched_control/split_ids.json").read_bytes())["train"]
rows = {}
for line in open(HERE.parent / "exp08_musique/data/musique_ans_v1.0_train.jsonl", encoding="utf8"):
    r = json.loads(line)
    rows[r["id"]] = r
rows = [rows[i] for i in ids]
rows = [rows[i] for i in np.random.default_rng(9).permutation(len(rows))[:1000]]  # the selection made in exp12's train.py
texts = {t for r in rows for t in (r["question"], *(p["title"] + ". " + p["paragraph_text"] for p in r["paragraphs"]))}
print(len(rows), "questions,", len(texts), "different texts")
verbs = sorted({w for t in TEST for v in parse(t)[1] for w in v})
hit = {v: sum(bool(re.search(rf"\b{v}\b", t, re.I)) for t in texts) for v in verbs}
print(sum(h > 0 for h in hit.values()), "of", len(verbs), "verb forms occur; median texts per form", sorted(hit.values())[len(hit) // 2])
print("most frequent", sorted(hit.items(), key=lambda z: -z[1])[:10])
name = r"[A-Z]\w+(?: [A-Z]\w+)*"
for label, rx in (("according to", r"\baccording to\b"), ("who once met", r"who once met"), ("'s rival", r"'s rival\b"),
                  ("NAME, who ... , VERBed", rf"{name}, who [^,.]*{name}[^,.]*, \w+ed\b"), ("NAME, who VERBed", rf"{name}, who \w+ed\b"),
                  ("VERBed by NAME's WORD NAME", rf"\w+ed by {name}'s \w+ {name}"), ("VERBed by NAME, NAME's", rf"\w+ed by {name}, {name}'s")):
    print(f"{label:28s}", sum(bool(re.search(rx, t, re.I if label[0].islower() or label[0] == "'" else 0)) for t in texts), "texts")
