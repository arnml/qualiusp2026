import importlib.util, json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
P = Path(__file__).resolve().parent.parent
def module(name):
    spec = importlib.util.spec_from_file_location(name, P / f"{name}.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
tree = module("tree_crf"); lex = tree.lex
DA = len(lex.UNARY)

def nll(w, blocks, mode):
    a, b, c = w[:DA], w[DA:DA+4], w[DA+4:]
    total, ga, gb, gc = 0.5*w@w, a.copy(), b.copy(), c.copy()
    for block in blocks:
        s = block["s"]; k = s.shape[1]
        for sl, logdet, L, r, sub, f, m in tree.scores(block, a, b, c):
            diagL = L[..., np.arange(k), np.arange(k)]
            if mode == "head":
                logdet = np.log(diagL).sum(-1)
            q = len(logdet); top = logdet.max(1, keepdims=True)
            logz = top[:,0] + np.log(np.exp(logdet-top).sum(1))
            p = np.exp(logdet - logz[:,None]); gold = block["gold"][sl]
            total += float((logz - logdet[np.arange(q), gold]).sum())
            weight = p.copy(); weight[np.arange(q), gold] -= 1
            if mode == "head":
                diag = 1/diagL; edge = sub*diag[:,:,None,:]
            else:
                inv = np.linalg.inv(L); diag = inv[..., np.arange(k), np.arange(k)]
                edge = sub*(diag[:,:,None,:] - np.swapaxes(inv,-1,-2))
            root = r[:, s]*diag
            ga += np.einsum("qs,qsk,qskd->d", weight, root, f[:, s], optimize=True)
            feats = m[:, s[:,:,None], s[:,None,:]]
            gb += np.einsum("qs,qsij,qsijd->d", weight, edge, feats, optimize=True)
            gc += np.einsum("qs,qsj,qsjd->d", weight, edge.sum(-2), f[:, s], optimize=True)
    return total, np.concatenate([ga, gb, gc])

def predict(rows, w, mode):
    a, b, c = w[:DA], w[DA:DA+4], w[DA+4:]; hit = []
    for r in rows:
        block = tree.pack([r])[0]
        _, logdet, L, *_ = next(tree.scores(block, a, b, c))
        k = L.shape[-1]
        sc = np.log(L[..., np.arange(k), np.arange(k)]).sum(-1)[0] if mode == "head" else logdet[0]
        hit.append(int(np.argmax(sc)) == int(block["gold"][0]))
    return np.array(hit)

def cv(rows, mode, fold):
    hit = np.zeros(len(rows), bool)
    for f in range(5):
        tr = [rows[i] for i in np.where(fold != f)[0]]; te = np.where(fold == f)[0]
        w = minimize(nll, np.zeros(2*DA+4), args=(tree.pack(tr), mode), jac=True, method="L-BFGS-B", options=dict(maxiter=120)).x
        hit[te] = predict([rows[i] for i in te], w, mode)
    return hit

def heuristic(rows):
    # zero-parameter: r = e^{4*title_in_q} ; A = e^{4*(j named in i or i named in j)}; tree det
    w = np.zeros(2*DA+4); w[3] = 4; w[DA] = 4; w[DA+1] = 4
    return predict(rows, w, "tree")

name = sys.argv[3]
rows, _ = lex.load(name); tree.directed(rows)
g = lex.groups(rows); fold = np.random.default_rng(0).permutation(g.max()+1)[g] % 5
raw = json.loads((lex.DATA / f"{name}.json").read_bytes())
typ = {r["question"]: r.get("type", "na") for r in raw}
t = np.array([typ[r["q"]] for r in rows])
out = {}
res = {}
res["tree"] = cv(rows, "tree", fold); res["head_no_cycle_excl"] = cv(rows, "head", fold)
res["zero_param_rule"] = heuristic(rows)
# gold connectivity by title mention vs random
conn = np.mean([ (r["d"][np.ix_(r["gold"], r["gold"])][:,:,0].sum() > 0) for r in rows])
tq = np.mean([ r["u"][r["gold"],3].max() > 0 for r in rows])
# ablations
import copy
keep = {}
for label, zero_edge, zero_un in (("no_title_mention_edges", [0,1], []), ("no_title_feats_at_all", [0,1], [2,3]), ("only_title_feats", [2,3], [0,1])):
    rr = []
    for r in rows:
        x = dict(r); x["d"] = r["d"].copy(); x["u"] = r["u"].copy(); x["d"][:,:,zero_edge] = 0; x["u"][:,zero_un] = 0; rr.append(x)
    res[label] = cv(rr, "tree", fold)
by = lambda v: {"all": round(100*float(v.mean()),1), **{x: round(100*float(v[t==x].mean()),1) for x in np.unique(t)}}
out = dict(n=len(rows), types={x:int((t==x).sum()) for x in np.unique(t)}, gold_linked_by_title_mention=round(100*float(conn),1), gold_has_title_in_q=round(100*float(tq),1),
           exact={k: by(v) for k, v in res.items()}, tree_minus_head=lex.compare(res["tree"], res["head_no_cycle_excl"], g))
print(name, json.dumps(out, indent=1), flush=True)
