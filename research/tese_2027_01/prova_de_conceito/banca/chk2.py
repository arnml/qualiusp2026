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
res["head"]=cv(rows,"head",fold); print("head",round(100*res["head"].mean(),1),flush=True)
res["tree"]=cv(rows,"tree",fold); print("tree",round(100*res["tree"].mean(),1),flush=True)
k=np.array([len(r["gold"]) for r in rows])
print({int(x):(round(100*res["tree"][k==x].mean(),1),round(100*res["head"][k==x].mean(),1)) for x in np.unique(k)})
print(lex.compare(res["tree"],res["head"],g))
