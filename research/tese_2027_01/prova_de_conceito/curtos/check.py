"""Exploratory CPU checks (nothing registered; dev questions already used). 
python3 -I -B check.py <dataset dir> <repo>"""
import importlib.util, json, math, re, sys
from pathlib import Path
import numpy as np
PD = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("ns", PD / "neural_stack.py"); ns = importlib.util.module_from_spec(spec); spec.loader.exec_module(ns)
rows = ns.load(Path(sys.argv[2]))
z = np.load(PD / 'hits_neural_stack.npz')
assert len(rows) == len(z['k']) and all(len(r['gold']) == k for r, k in zip(rows, z['k']))
recs = {r['id']: r for r in json.loads((Path(sys.argv[1]) / 'musique.json').read_text(encoding='utf8'))}
g = ns.linked(rows)
tok = lambda s: re.findall(r"[a-z0-9]+", s.lower())
out = {}
def boot(d, g, n=5000, seed=0):
    rng = np.random.default_rng(seed); gi = np.unique(g, return_inverse=True)[1]
    s = np.bincount(gi, d); c = np.bincount(gi); p = rng.integers(0, len(s), (n, len(s)))
    b = s[p].sum(1) / c[p].sum(1)
    return [round(100 * float(d.mean()), 1)] + [round(100 * float(v), 1) for v in np.quantile(b, (.025, .975))]

# ---- 1. bias-only unary model: features with no neural score
X, Y, Q = [], [], []
for qi, r in enumerate(rows):
    qt = tok(r['q']); qs = set(qt); docs = [tok(t + ' ' + p) for t, p in r['c']]
    n = len(docs); df = {}
    for d in docs:
        for w in set(d): df[w] = df.get(w, 0) + 1
    idf = {w: math.log(1 + (n - c + .5) / (c + .5)) for w, c in df.items()}
    avg = np.mean([len(d) for d in docs])
    qcap = set(re.findall(r"\b[A-Z][a-z]+\b", r['q'][1:]))
    for j, d in enumerate(docs):
        tf = {}
        for w in d: tf[w] = tf.get(w, 0) + 1
        bm = sum(idf.get(w, 0) * tf[w] * 2.2 / (tf[w] + 1.2 * (.25 + .75 * len(d) / avg)) for w in qs if w in tf)
        cover = sum(idf.get(w, 0) for w in qs if w in tf) / (sum(idf.get(w, 0) for w in qs) + 1e-9)
        title = r['c'][j][0]
        tin = float(title.lower() in r['q'].lower())
        caps = len(qcap & set(re.findall(r"\b[A-Z][a-z]+\b", r['c'][j][1])))
        X.append([bm, cover, tin, caps, j / max(n - 1, 1), math.log(len(d) + 1), 1.0]); Y.append(j in r['gold']); Q.append(qi)
X, Y, Q = np.array(X), np.array(Y, float), np.array(Q)
names = ['bm25', 'idf_cover', 'title_in_q', 'shared_caps', 'position', 'log_len', 'one']
def fit(Xa, ya, it=300):
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-9; sd[-1] = 1; mu[-1] = 0
    A = (Xa - mu) / sd; w = np.zeros(A.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-A @ w)); H = (A * (p * (1 - p))[:, None]).T @ A + np.eye(len(w)); w -= np.linalg.solve(H, A.T @ (p - ya) + w)
    return lambda B: ((B - mu) / sd) @ w
def cv(cols):
    fold = np.random.default_rng(0).permutation(g.max() + 1)[g] % 5
    sc = np.zeros(len(Y))
    for f in range(5):
        tr = np.isin(Q, np.where(fold != f)[0]); te = ~tr
        sc[te] = fit(X[tr][:, cols], Y[tr])(X[te][:, cols])
    hit = np.zeros(len(rows))
    for qi, r in enumerate(rows):
        m = np.where(Q == qi)[0]; k = len(r['gold'])
        hit[qi] = set(np.argsort(-sc[m])[:k].tolist()) == set(r['gold'])
    return hit, sc
sets = {'position_only': [4, 6], 'length_only': [5, 6], 'position+length': [4, 5, 6], 'lexical_no_title': [0, 1, 3, 6], 'all_bias': list(range(7))}
bias = {}
for n, c in sets.items():
    h, s = cv(c); bias[n] = round(100 * h.mean(), 1)
    if n == 'all_bias': hb, sb = h, s
out['bias_only_unary_exact'] = bias
pos = np.concatenate([np.array(r['gold']) / (len(r['c']) - 1) for r in rows])
out['gold_position_mean_(0.5_if_uniform)'] = round(float(pos.mean()), 3)
gl = np.array([len(tok(r['c'][j][1])) for r in rows for j in r['gold']]); nl = np.array([len(tok(p)) for r in rows for j, (t, p) in enumerate(r['c']) if j not in r['gold']])
out['length_tokens_gold_vs_other_mean'] = [round(float(gl.mean()), 1), round(float(nl.mean()), 1)]

# ---- 2. is the bridge lexically visible?  3. natural decoys
one, it, ch = z['oneshot'], z['iterative'], z['chain']
vis_title, vis_ans, decoy, ans_in_q = [], [], [], []
for r in rows:
    dec = recs[r['id']]['question_decomposition']; paras = {p['idx']: p for p in recs[r['id']]['paragraphs']}
    tl, al, dc = [], [], []
    for j, s in enumerate(dec):
        refs = [int(x) - 1 for x in re.findall(r"#(\d+)", s['question'])]
        for i in refs:
            a = dec[i]['answer'].lower(); src = paras[dec[i]['paragraph_support_idx']]; dst = paras[s['paragraph_support_idx']]
            tl.append(dst['title'].lower() in src['paragraph_text'].lower() or src['title'].lower() in dst['paragraph_text'].lower())
            al.append(a in (dst['title'] + ' ' + dst['paragraph_text']).lower())
            dc.append(sum(a in (p['title'] + ' ' + p['paragraph_text']).lower() for p in paras.values() if not p['is_supporting']))
    vis_title.append(all(tl) if tl else False); vis_ans.append(all(al) if al else False); decoy.append(min(dc) if dc else 0)
vis_title, vis_ans, decoy = np.array(vis_title), np.array(vis_ans), np.array(decoy)
def strat(name, m):
    out[name] = {}
    for lab, q in (('yes', m), ('no', ~m)):
        out[name][lab] = dict(n=int(q.sum()), oneshot=round(100 * one[q].mean(), 1), iterative=round(100 * it[q].mean(), 1), lexchain=round(100 * ch[q].mean(), 1),
                              iter_minus_oneshot=boot((it - one)[q], g[q]), chain_minus_iter=boot((ch - it)[q], g[q]))
strat('all_links_title_visible', vis_title); strat('bridge_answer_string_in_next_gold', vis_ans); strat('has_nonsupporting_passage_with_bridge_answer(decoy>=1)', decoy >= 1); strat('decoy>=3', decoy >= 3)
hard = sb_q = None
# bias-hard = bias-only unary misses; and probability-of-gold quantiles
strat('bias_only_unary_gets_exact_set', hb > 0)
# overlap of the two gains
gi, gc = (it > one), (ch > one + 0.5)
out['gain_overlap'] = dict(iter_gains=int(gi.sum()), chain_gains=int(gc.sum()), both=int((gi & gc).sum()),
    share_of_iter_gains_also_fixed_by_lexchain=round(100 * (gi & gc).sum() / gi.sum(), 1),
    iter_right_chain_wrong=int(((it == 1) & (ch < .5)).sum()), chain_right_iter_wrong=int(((ch > .5) & (it == 0)).sum()), both_right=int(((it == 1) & (ch > .5)).sum()), n=len(rows))
# chance level of overlap under independence given oneshot-wrong
w = one == 0
out['given_oneshot_wrong'] = dict(n=int(w.sum()), iter_right=round(100 * it[w].mean(), 1), chain_right=round(100 * (ch[w] > .5).mean(), 1),
    both=round(100 * ((it[w] == 1) & (ch[w] > .5)).mean(), 1), expected_both_if_independent=round(100 * it[w].mean() * (ch[w] > .5).mean(), 1))
json.dump(out, open('/tmp/short/check.json', 'w'), indent=1); print(json.dumps(out, indent=1))

# ---- 4. decoy effect within k, and interaction (difference of iterative gains between strata)
ex = {}
k = z['k']
for kk in (2, 3, 4):
    for lab, q in (('decoy', (decoy >= 1) & (k == kk)), ('clean', (decoy == 0) & (k == kk))):
        ex[f'k{kk}_{lab}'] = dict(n=int(q.sum()), oneshot=round(100 * one[q].mean(), 1), iterative=round(100 * it[q].mean(), 1), lexchain=round(100 * ch[q].mean(), 1))
rng = np.random.default_rng(1); gi_ = np.unique(g, return_inverse=True)[1]; G = gi_.max() + 1
def inter(d, m, kmask=None):
    vals = []
    base = np.ones(len(d), bool) if kmask is None else kmask
    def stat(wt):
        a = (wt * d * (m & base)).sum() / max((wt * (m & base)).sum(), 1e-9); b = (wt * d * (~m & base)).sum() / max((wt * (~m & base)).sum(), 1e-9); return a - b
    obs = stat(np.ones(len(d)))
    for _ in range(4000):
        c = np.bincount(rng.integers(0, G, G), minlength=G)[gi_]; vals.append(stat(c))
    return [round(100 * obs, 1)] + [round(100 * float(v), 1) for v in np.quantile(vals, (.025, .975))]
ex['interaction_(iter-oneshot)_decoy_minus_clean'] = inter(it - one, decoy >= 1)
ex['interaction_k2_only'] = inter(it - one, decoy >= 1, k == 2)
ex['interaction_(chain-oneshot)_decoy_minus_clean'] = inter(ch - one, decoy >= 1)
# which picks does the iterative model make on decoy questions: is a wrong pick a decoy?
tot = hitdec = 0; base_rate = []
for r, dcount in zip(rows, decoy):
    if dcount < 1: continue
    dec = recs[r['id']]['question_decomposition']; paras = recs[r['id']]['paragraphs']
    answers = [s['answer'].lower() for s in dec[:-1]]
    isdec = {p['idx'] for p in paras if not p['is_supporting'] and any(a in (p['title'] + ' ' + p['paragraph_text']).lower() for a in answers)}
    nons = [p['idx'] for p in paras if not p['is_supporting']]
    base_rate.append(len(isdec) / len(nons))
    for name in ('iterative', 'oneshot'):
        wrong = [j for j in r[name] if j not in r['gold']]
        ex.setdefault(f'wrong_picks_{name}', [0, 0]); ex[f'wrong_picks_{name}'][0] += len(wrong); ex[f'wrong_picks_{name}'][1] += sum(j in isdec for j in wrong)
ex['decoy_share_of_nonsupporting_(chance_rate)'] = round(100 * float(np.mean(base_rate)), 1)
for name in ('iterative', 'oneshot'):
    a, b = ex[f'wrong_picks_{name}']; ex[f'wrong_picks_{name}'] = dict(wrong=a, are_decoys=b, pct=round(100 * b / a, 1))
json.dump(ex, open('/tmp/short/check_decoy.json', 'w'), indent=1); print(json.dumps(ex, indent=1))
