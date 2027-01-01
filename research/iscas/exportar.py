import json, re, sys
sample, design, data, out = sys.argv[1:5]
d = {q["id"]: q for q in json.load(open(design))["new"]}
rows = {r["id"]: r for r in map(json.loads, open(data, encoding="utf8"))}
res = []
for s in json.load(open(sample)):
    q, r = d[s["id"]], rows[s["id"]]
    ps = sorted(r["paragraphs"], key=lambda p: p["idx"])
    text = [f"{p['title'].strip()}. {p['paragraph_text'].strip()}" for p in ps]
    dec = r["question_decomposition"]
    steps = [[re.sub(r"#(\d+)", lambda m: "[" + dec[int(m[1]) - 1]["answer"] + "]", x["question"]), x["answer"]] for x in dec]
    assert s["decoy"] in q["decoys"] and s["decoy"] not in q["chain"]
    at = {p["idx"]: i for i, p in enumerate(ps)}
    assert q["chain"] == [at[x["paragraph_support_idx"]] for x in dec], s
    res.append(dict(n=s["n"], id=s["id"], question=r["question"], steps=steps, bridge=q["bridge"], step=q["step"], gold=[text[c] for c in q["chain"]], decoy=text[s["decoy"]]))
json.dump(res, open(out, "w", encoding="utf8"), indent=1, ensure_ascii=False)
print(len(res), "pairs written")
