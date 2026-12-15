"""T4 scoring. The notebook verifies the sources and frozen manifest first."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from analyze import MODELS, N, analyze
from prepare import prepare

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"exp12_matched_control"))
from evaluate import build, configs


@torch.inference_mode()
def winners(model, rows, task, prior=None):
    # Sort by input length for efficient padding, then restore manifest order.
    jobs = []
    for t, r in enumerate(rows):
        if task < 5:
            q = r["q"] + [102] + r["prefix"][task]
            pool = r["pool"]
        else:
            q = r["q"] if prior is None else r["q"] + [102] + r["seq"][prior[t]]
            pool = [j for j in range(20) if prior is None or j != prior[t]]
        left = [101] + q + [102]
        for j in pool:
            ids = left + r["seq"][j] + [102]
            jobs.append((len(ids),t,j,len(left),ids))
    jobs.sort(key=lambda x:x[0])
    assert jobs[-1][0] <= 512
    scores = np.full((len(rows),20),-np.inf)
    for start in range(0,len(jobs),96):
        batch = jobs[start:start+96]
        arr = np.zeros((3,len(batch),batch[-1][0]),dtype=np.int64)
        for u,(n,t,j,l,ids) in enumerate(batch):
            arr[0,u,:n] = ids
            arr[1,u,:n] = 1
            arr[2,u,l:n] = 1
        x,mask,types = torch.from_numpy(arr).to("cuda")
        logits = model(input_ids=x,attention_mask=mask,token_type_ids=types).logits.view(-1).cpu().numpy()
        assert np.isfinite(logits).all()
        for (_,t,j,_,_),v in zip(batch,logits,strict=True):
            scores[t,j] = v
    return scores.argmax(1)


def main():
    out = Path(os.environ["OUT"])
    rows, manifest = prepare(Path(os.environ["TRAIN"]),Path(os.environ["A1_DIR"])/"tokenizer.json")
    assert manifest == json.loads((HERE/"manifest.json").read_bytes()) and len(rows)==N
    data = json.loads((out/"run.json").read_bytes())
    cfg = configs()
    data["hits"] = {}
    for m, key in zip(MODELS, ("ctrl_iter","g_r2","iter_iter"),strict=True):
        model = build(cfg[key][0]())
        orders = []
        for task in range(5):
            orders.append(winners(model,rows,task))
            print(m,task,"complete",flush=True)
        first = winners(model,rows,5)
        second = winners(model,rows,5,first)
        assert (first!=second).all()
        targets = np.array([r["j"] for r in rows])
        hits = [v==targets for v in orders]
        hits.append([{a,b}=={r["i"],r["j"]} for a,b,r in zip(first,second,rows,strict=True)])
        data["hits"][m] = np.packbits(np.array(hits)).tobytes().hex()
        np.save(out/(m+".npy"),np.array(orders+[first,second]))
        del model
    result = analyze(data)
    for name,obj in [("hits",data),("results",result)]:
        (out/(name+".json")).write_text(json.dumps(obj,indent=2)+"\n")
    print("EXP18_HITS",json.dumps(data))
    print("EXP18_RESULT",json.dumps(result))


if __name__ == "__main__":
    main()
