"""Construct the score-blind allocation and reproduce the actual model inputs."""
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
TRAIN = "83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a"
TOKENIZER = "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def norm(s):
    s = unicodedata.normalize("NFKD", s.casefold())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " " + " ".join(re.findall(r"[^\W_]+", s)) + " "


def aliases(s):
    a = [s, re.sub(r"\([^)]*\)", "", s), re.sub(r"^(the|a|an) ", "", s, flags=re.I)]
    return {norm(x) for x in a if norm(x).strip()}


def overlap(a, b):
    x, y = set(a.split()), set(b.split())
    return len(x & y) / max(1, len(x | y))


def valid(r, p):
    return (p["title"] not in r["titles"] and not any(a in p["text"] for a in r["answers"])
            and all(overlap(p["text"], s) < .7 for s in r["supports"]))


def shuffled(tok, seq, key):
    groups = []
    for t in seq:
        if groups and tok.id_to_token(t).startswith("##"):
            groups[-1].append(t)
        else:
            groups.append([t])
    order = sorted(range(len(groups)), key=lambda i: digest(f"shuffle:{key}:{i}"))
    return [t for i in order for t in groups[i]]


def splits(i):
    return json.loads(next(EXP.glob(f"exp{i:02}_*/split_ids.json")).read_bytes())


def prepare(path, tokenizer):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == TRAIN
    vocab = json.loads(tokenizer.read_bytes())["model"]["vocab"]
    assert digest(json.dumps(vocab,sort_keys=True)) == "f21ba7d9e039a58203c4dcbab3b89aacd44946d8dba15c12b61666cf93b786c1"
    tok = Tokenizer.from_file(str(tokenizer))
    tok.no_truncation()
    tok.no_padding()
    assert [tok.token_to_id(t) for t in ["[PAD]", "[CLS]", "[SEP]"]] == [0, 101, 102]
    old = {k for i in range(8,16) for ids in splits(i).values() for k in ids}
    train = splits(12)["train"]
    seen = {train[i] for i in np.random.default_rng(9).permutation(len(train))[:1000]}
    atoms, rows, sample = set(), [], []
    with path.open(encoding="utf8") as f:
        for r in map(json.loads, f):
            d = r["question_decomposition"]
            if r["id"] in seen:
                atoms.update(z["id"] for z in d)
            if r["id"] not in old and len(d) == 2:
                rows.append(r)
    counts = Counter(available=len(rows))
    selected = set()
    for r in sorted(rows, key=lambda r: digest("exp18:" + r["id"])):
        a, b = r["question_decomposition"]
        pair = {a["id"], b["id"]}
        ps = sorted(r["paragraphs"], key=lambda p: p["idx"])
        i, j = a["paragraph_support_idx"], b["paragraph_support_idx"]
        if (len(pair) != 2 or i == j or len(ps) != 20 or [p["idx"] for p in ps] != list(range(20))
                or {p["idx"] for p in ps if p["is_supporting"]} != {i,j}
                or not re.search(r"#1\b", b["question"])):
            counts["structure"] += 1
            continue
        if pair & (atoms | selected):
            counts["shared_atom"] += 1
            continue
        raw = [p["title"].strip()+". "+p["paragraph_text"].strip() for p in ps]
        first = aliases(a["answer"])
        answers = first | aliases(b["answer"]) | aliases(r["answer"])
        for s in r.get("answer_aliases", []):
            answers.update(aliases(s))
        if not any(x in norm(raw[i]) for x in first) or any(x in norm(r["question"]) for x in first):
            counts["bridge"] += 1
            continue
        q, *seq = [x.ids for x in tok.encode_batch([r["question"], *raw], add_special_tokens=False)]
        n = len(seq[i])
        sizes = sorted(map(len, seq))
        if not 32 <= n <= 192 or len(q)+sum(sizes[-2:])+4 > 512:
            counts["length"] += 1
            continue
        parts = [dict(title=norm(p["title"]), text=norm(t), ids=z, idx=k)
                 for k,(t,p,z) in enumerate(zip(raw,ps,seq))]
        item = dict(id=r["id"], q=q, seq=seq, parts=parts, i=i, j=j, n=n, first=first,
                    titles={parts[k]["title"] for k in [i,j]}, answers=answers,
                    supports=[parts[k]["text"] for k in [i,j]])
        neg = [p for p in parts if n <= len(p["ids"]) <= 1.2*n and valid(item,p)]
        if not neg:
            counts["negative"] += 1
            continue
        item["k"] = min(neg,key=lambda p:(len(p["ids"]),p["idx"]))["idx"]
        selected.update(pair)
        sample.append(item)
    counts["selected"] = len(sample)
    print(counts,flush=True)
    manifest, checks = [], []
    for t, r in enumerate(sample):
        i,j,k,n = (r[x] for x in ("i","j","k","n"))
        parts = r["parts"]
        donor, p = next((other,p) for other in sample[t+1:]+sample[:t]
                        for p in other["parts"] if p["idx"] not in (other["i"],other["j"])
                        and n <= len(p["ids"]) <= 1.2*n and valid(r,p)
                        and all(overlap(p["text"],z["text"]) < .7 for z in parts))
        seq = r["seq"]
        r["pool"] = [x for x in range(20) if x not in (i,k)]
        r["prefix"] = [seq[i],seq[k][:n],p["ids"][:n],shuffled(tok,seq[i],r["id"]),[]]
        assert [len(x) for x in r["prefix"]] == [n,n,n,n,0]
        manifest.append([r["id"],i,j,k,n,donor["id"],p["idx"],digest(json.dumps([r["q"],seq,r["prefix"]]))])
        def bridge(x):
            return any(a in parts[x]["text"] for a in r["first"])
        counts["target_bridge"] += int(bridge(j))
        counts["other_candidate_bridge"] += int(any(bridge(x) for x in r["pool"] if x != j))
        checks.append([n,len(seq[k])-n,len(p["ids"])-n,overlap(parts[i]["text"],parts[j]["text"]),
                       overlap(parts[k]["text"],parts[j]["text"])])
    stats = dict(zip(["prefix","trim_same","trim_other","jaccard_correct_target","jaccard_same_target"],
                     np.mean(checks,axis=0).round(6).tolist()))
    return sample, dict(counts=dict(counts), means=stats, rows=manifest)


if __name__ == "__main__":
    _, data = prepare(Path(sys.argv[1]),Path(sys.argv[2]))
    print(data["means"])
    assert len(data["rows"]) == 491
    with (HERE/"manifest.json").open("x",encoding="utf8") as f:
        json.dump(data,f,indent=1)
        f.write("\n")
