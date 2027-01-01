"""Texts of every decoy of the 744 exp38 questions. No picks are written.
usage: python exportar_todas.py exp38/design.json musique_ans_v1.0_train.jsonl decoys_all.json"""
import json, re, sys
design, data, out = sys.argv[1:4]
rows = {r["id"]: r for r in map(json.loads, open(data, encoding="utf8"))}
res = []
for q in json.load(open(design))["new"]:
    r = rows[q["id"]]
    ps = sorted(r["paragraphs"], key=lambda p: p["idx"])
    at = {p["idx"]: i for i, p in enumerate(ps)}
    dec = r["question_decomposition"]
    assert q["chain"] == [at[x["paragraph_support_idx"]] for x in dec], q["id"]  # same data and order as exp38
    steps = [[re.sub(r"#(\d+)", lambda m: "[" + dec[int(m[1]) - 1]["answer"] + "]", x["question"]), x["answer"]] for x in dec]
    res.append(dict(id=q["id"], question=r["question"], steps=steps, bridge=q["bridge"], step=q["step"],
                    decoys={str(k): f"{ps[k]['title'].strip()}. {ps[k]['paragraph_text'].strip()}" for k in q["decoys"]}))
json.dump(res, open(out, "w", encoding="utf8"), ensure_ascii=False)
print(len(res), "questions,", sum(len(x["decoys"]) for x in res), "decoys")
