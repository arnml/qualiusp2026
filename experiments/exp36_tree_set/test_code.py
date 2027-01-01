"""Checks of exp36_kaggle.py without a GPU, the real models or the real MuSiQue file.

    python3 -B test_code.py [REPO/experiments] [--full]

The mathematics, the question selection (on the ids saved in the repository) and the analysis need numpy only. If torch,
transformers and safetensors are installed, the gradients are checked and the whole script runs end to end in smoke mode
on invented questions with tiny random models. --full runs it again with all 1,000 fitted and 2,312 evaluation questions.
"""
import contextlib
import io
import json
import re
import sys
import tempfile
from itertools import combinations, permutations, product
from math import exp, fsum, log
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp36_kaggle as m  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
EXP = Path(args[0]) if args else HERE.parent
close = lambda a, b, tol=1e-9: abs(a - b) <= tol * max(1.0, abs(b))


def logsum(v):
    top = max(v)
    return top + log(fsum(exp(x - top) for x in v))


def rooted_trees(k):
    """Every parent vector of k nodes (k stands for the question) without a cycle."""
    for parent in product(range(k + 1), repeat=k):
        def hangs(j):
            for _ in range(k + 1):
                if j == k:
                    return True
                j = parent[j]
            return False

        if all(hangs(j) for j in range(k)):
            yield parent


def brute_tree(root, edge, s):
    k = len(s)
    return logsum([sum(root[s[j]] if p == k else edge[s[p], s[j]] for j, p in enumerate(parent)) for parent in rooted_trees(k)])


def brute_chain(root, edge, s):
    n, orders = len(root), []
    for order in permutations(s):
        total = 0.0
        for t, j in enumerate(order):
            score = {c: logsum([root[c], *(edge[i, c] for i in order[:t])]) for c in range(n) if c not in order[:t]}
            total += score[j] - logsum(list(score.values()))
        orders.append(total)
    return logsum(orders)


def test_trees():
    assert [sum(1 for _ in rooted_trees(k)) for k in (1, 2, 3, 4)] == [1, 3, 16, 125]  # Cayley: (k+1)^(k-1)
    rng = np.random.default_rng(0)
    worst = 0.0
    for spread, kind in ((1, float), (8, float), (30, float), (30, np.float32), (8, np.float32)):
        root, edge = rng.normal(0, spread, 7).astype(kind), rng.normal(0, spread, (7, 7)).astype(kind)
        for k in (1, 2, 3, 4):
            s = m.subsets(7, k)[0]
            got = m.tree_scores(root, edge, s)
            want = [brute_tree(root.astype(float), edge.astype(float), t) for t in s]
            assert all(close(a, b, 1e-9 if kind is float else 2e-6) for a, b in zip(got, want)), (spread, kind, k)
            if spread == 1:  # and the determinant as written in the protocol
                for t, g in zip(s, got):
                    A = np.exp(edge[np.ix_(t, t)])
                    np.fill_diagonal(A, 0)
                    sign, det = np.linalg.slogdet(np.diag(np.exp(root[t]) + A.sum(0)) - A)
                    assert sign == 1 and close(g, det)
            elif (spread, kind, k) == (8, np.float32, 4):
                for t, b in zip(s, want):
                    A = np.exp(edge[np.ix_(t, t)])
                    np.fill_diagonal(A, 0)
                    worst = max(worst, abs(float(np.linalg.slogdet(np.diag(np.exp(root[t]) + A.sum(0)) - A)[1]) - b))
    print("trees: elimination = enumeration = slogdet; largest error of a plain 32-bit slogdet, potentials of sd 8:", worst)


def test_invariance():
    """Equal edges from every parent, A_ij = r_j a, leave the ranking of the sets to the unary terms (the start)."""
    rng = np.random.default_rng(1)
    root = rng.normal(0, 3, 9)
    for k in (2, 3, 4):
        s = m.subsets(9, k)[0]
        gap = m.tree_scores(root, root[None] + np.full((9, 9), 0.7), s) - m.unary_scores(root, None, s)
        assert np.ptp(gap) < 1e-9


def test_chain():
    rng = np.random.default_rng(2)
    for spread in (1, 10):
        root, edge = rng.normal(0, spread, 7), rng.normal(0, spread, (7, 7))
        got = m.chain_logp(root, edge, 4)
        for k in (1, 2, 3, 4):
            assert close(float(np.exp(got[k]).sum()), 1.0)  # locally normalised: the sets of each size sum to one
            assert all(close(a, brute_chain(root, edge, tuple(t)), 1e-8) for a, t in zip(got[k], m.subsets(7, k)[0]))
    root, edge = rng.normal(0, 2, 20), rng.normal(0, 2, (20, 20))
    assert len(m.subsets(20, 4)[0]) == 4845 and close(float(np.exp(m.chain_logp(root, edge, 4)[4]).sum()), 1.0)
    print("chain: dynamic programming = enumeration of orders")


def test_scores():
    rng = np.random.default_rng(3)
    root, edge = rng.normal(0, 2, 8), rng.normal(0, 2, (8, 8))
    for k in (2, 3, 4):
        s = m.subsets(8, k)[0]
        want = [sum(root[i] for i in t) + sum((edge[i, j] + edge[j, i]) / 2 for i, j in combinations(t, 2)) for t in s]
        assert np.allclose(m.pairsum_scores(root, edge, s), want)
        own = [sum(np.log(np.exp(root[j]) + sum(np.exp(edge[i, j]) for i in t if i != j)) for j in t) for t in s]
        assert np.allclose(m.nocycle_scores(root, edge, s), own)
        assert (m.tree_scores(root, edge, s) <= np.array(own) + 1e-9).all()  # trees are a subset of all parent choices
        for arm in m.ARMS:
            score = m.set_scores(arm, root, edge, (k,))[k]
            gold = tuple(int(i) for i in s[5])
            d = m.decode(arm, root, edge, gold)
            assert close(m.log_p(arm, root, edge, gold), d["logp_gold"])
            assert d["sets"][k - 2] == s[np.argmax(score)].tolist() and close(d["best"][k - 2], score.max())
            other = edge + np.diag(rng.normal(0, 50, 8))  # the diagonal is never used
            assert np.allclose(m.set_scores(arm, root, other, (k,))[k], score), arm
            turn = rng.permutation(8)  # renaming the passages renames the sets
            moved = m.set_scores(arm, root[turn], edge[np.ix_(turn, turn)], (k,))[k]
            index = m.subsets(8, k)[1]
            assert np.allclose(moved, [score[index[tuple(sorted(turn[t]))]] for t in s]), arm
    top = np.argsort(-root)[:3]
    assert m.decode("unary", root, edge, (0, 1, 2))["sets"][1] == sorted(top.tolist())


def fake(n_groups, rates, seed=0, per=4, seeds=(0, 1, 2)):
    """Synthetic run: each model finds the gold set with its own rate, with errors shared inside linked groups."""
    rng = np.random.default_rng(seed)
    record, raw = [], []
    for g in range(n_groups):
        for _ in range(per):
            h = int(rng.integers(2, 5))
            record.append(dict(id=f"q{len(record)}", hops=h, chain=list(range(h)), group=g, whole_file_group=g // 2,
                               support_seen_in_fitting=bool(rng.random() < 0.1)))
    common = np.repeat(rng.random(n_groups), per)
    for name, rate in rates.items():
        for s in seeds:
            u = np.where(rng.random(len(record)) < 0.5, common, rng.random(len(record)))
            z = dict(model=name, seed=s, picks=[r["chain"] if x < rate else list(range(1, r["hops"] + 1)) for r, x in zip(record, u)])
            if name in m.ARMS:
                k = np.array([r["hops"] for r in record])
                logz = rng.normal(0, 1, (len(k), 3)) + 4 * (np.array(m.SIZES) == k[:, None]) + [5, 0, -5]
                z.update(best=logz.tolist(), logz=logz.tolist(), logp_gold=[-1.0] * len(k), fit_logz=logz.tolist(), fit_k=k.tolist())
            raw.append(z)
    return raw, record


def test_analysis():
    assert np.allclose(list(m.holm(dict(a=0.01, b=0.04, c=0.03, d=0.005)).values()), [0.02, 0.03, 0.06, 0.06])
    assert list(m.holm(dict(a=0.01, b=0.04, c=0.03, d=0.005))) == ["d", "a", "c", "b"]
    # exact sign-flip p of 10 groups by enumeration
    rng = np.random.default_rng(4)
    g = np.repeat(np.arange(10), 3)
    d = rng.normal(0.4, 1, 30)
    s = np.bincount(g, d)
    flips = np.array(list(product((-1, 1), repeat=10))) @ s
    assert abs(m.sign_flip(d, g) - np.mean(np.abs(flips) >= abs(s.sum()) - 1e-9)) < 0.006
    assert abs(m.sign_flip(d, g, two_sided=False) - np.mean(flips >= s.sum() - 1e-9)) < 0.006
    assert m.sign_flip(np.zeros(30), g) == 1.0
    # size bias: recovered when the sizes follow the model
    logz = rng.normal(0, 1, (20000, 3))
    true = np.array([0.0, 1.0, -2.0])
    p = np.exp(logz + true)
    k = [m.SIZES[i] for i in (rng.random(20000)[:, None] > np.cumsum(p / p.sum(1, keepdims=True), 1)).sum(1)]
    assert np.abs(m.size_bias(logz, k) - true).max() < 0.1
    assert np.isfinite(m.size_bias(logz[:50] * 1e3, [2] * 50)).all()

    ok = dict(valid=True)
    rates = dict(tree=0.60, nocycle=0.55, pairsum=0.50, unary=0.40, chain=0.50, sel_evidence_iter=0.58, sel_question_1shot=0.40)
    raw, record = fake(600, rates)
    r = m.analyze(raw, record, ok)
    assert r["decision"] == "go on" and r["marks"]["H1_noninferior_to_iterative"]
    assert abs(r["exact_set"]["all"]["tree"] - 0.60) < 0.04
    assert all(v["right_size"] > 0.8 for k, v in r["size_chosen"].items() if k != "contrasts")
    json.dumps(r)
    again = m.analyze(raw[::-1], record, ok)
    assert again == r
    assert m.analyze(raw, record, dict(valid=False))["decision"] == "not established: H1_noninferior_to_iterative"
    assert m.analyze(raw[1:], record, ok)["decision"] == "incomplete"
    assert m.analyze(raw, record, ok, smoke=True)["decision"] == "smoke: no decision"
    raw, record = fake(600, dict(rates, unary=0.59))
    assert m.analyze(raw, record, ok)["decision"] == "stop"
    raw, record = fake(600, dict(rates, pairsum=0.60, sel_evidence_iter=0.70))
    r = m.analyze(raw, record, ok)
    assert r["decision"] == "not established: H1_noninferior_to_iterative, H2_above_pairsum", r["decision"]
    # under no difference, linked errors included, the test and the interval keep their level
    low, outside = 0, 0
    flips, draws = m.FLIPS, m.DRAWS
    m.FLIPS, m.DRAWS = 5000, 1000
    for t in range(400):
        rng = np.random.default_rng(100 + t)
        g = np.repeat(np.arange(120), rng.integers(1, 9, 120))
        d = np.round(rng.normal(0, 0.4, 120)[g] + rng.normal(0, 0.4, len(g)), 1)
        low += m.sign_flip(d, g) < 0.05
        lo, hi = m.interval(d, g)["ci"]
        outside += not lo <= 0 <= hi
    m.FLIPS, m.DRAWS = flips, draws
    assert 0.02 < low / 400 < 0.085 and 0.02 < outside / 400 < 0.10, (low, outside)
    print("analysis: decisions, Holm, exact sign flips; false positives at 5%:", low / 400, "interval misses:", outside / 400)


WORDS = [a + b for a in "ba ce di fo gu la me ni po ru".split() for b in "ta se ki vo lu ra ne mi so pu".split()]


def invented_rows():
    """Questions with the real ids and links of the training file, as far as the repository saves them, and invented text."""
    pat = re.compile(r'"([234]hop\d?__[\d_]+)"')
    ids, dev = set(), set()
    for f in EXP.glob("exp*/*.json"):
        ids |= set(pat.findall(f.read_text()))
    for n in ("exp08_musique", "exp09_iterative_rerank", "exp13_cascade", "exp15_answer_f1"):
        for k, v in json.loads((EXP / n / "split_ids.json").read_bytes()).items():
            dev |= set(v) if "dev" in k or k == "test" else set()
    dev |= set(pat.findall((EXP / "exp35_fair_tuning/heldout.json").read_text()))
    rng, rows = np.random.default_rng(5), []
    say = lambda n: " ".join(rng.choice(WORDS, n))
    for i in sorted(ids - dev):
        atoms = i.split("__")[1].split("_")
        gold = rng.choice(20, len(atoms), replace=False).tolist()
        text = [say(int(rng.integers(4, 14))) for _ in range(20)]
        names = [say(2) for _ in atoms]
        for t, j in enumerate(gold):
            text[j] = " ".join(names[max(0, t - 1) : t + 1]) + " " + text[j]
        rows.append(dict(id=i, question=names[0] + " " + say(4), paragraphs=[
            dict(idx=j, title=say(1), paragraph_text=t, is_supporting=j in gold) for j, t in enumerate(text)],
            question_decomposition=[dict(id=a, question="x", answer=n, paragraph_support_idx=j) for a, n, j in zip(atoms, names, gold)]))
    return rows


def repo_modules():
    sys.path[:0] = [str(EXP / n) for n in ("exp12_matched_control", "exp25_oracle_bridge", "exp26_answer_control")]
    import exp25_kaggle

    return exp25_kaggle


def test_selection(rows):
    x = repo_modules()
    fit, chosen, record = m.choose(rows, x, EXP)
    assert len(fit) == 1000 and len(chosen) == len(record) == 2312
    hops = np.array([r["hops"] for r in record])
    assert [(hops == h).sum() for h in m.SIZES] == [1156, 1040, 116]
    atoms = {z["id"] for r in fit for z in r["question_decomposition"]}
    assert not any(z["id"] in atoms for r in chosen for z in r["question_decomposition"])
    owner = {}
    for r, z in zip(chosen, record):  # a subquestion belongs to one group only, and the chain is the annotated one
        assert r["id"] == z["id"] and [r["paragraphs"][j]["is_supporting"] for j in z["chain"]] == [True] * z["hops"]
        for q in r["question_decomposition"]:
            assert owner.setdefault(q["id"], z["group"]) == z["group"]
    size = np.bincount(np.unique([z["group"] for z in record], return_inverse=True)[1])
    print("selection: 2312 questions,", len(size), "groups, largest", size.max(), "(the real file holds more two-hop ids)")


def torch_parts():
    try:
        import safetensors  # noqa: F401
        import torch
        import transformers
    except ImportError as e:
        print("SKIPPED the torch checks:", e)
        return None
    transformers.utils.logging.disable_progress_bar()
    torch.set_num_threads(1)  # many small operations: threads only add waiting
    return torch, transformers


def test_torch(torch):
    rng = np.random.default_rng(6)
    for arm in m.ARMS:
        for k in (2, 3, 4):
            root = torch.tensor(rng.normal(0, 3, 7), requires_grad=True)
            edge = torch.tensor(rng.normal(0, 3, (7, 7)), requires_grad=True)
            gold = (0, 2, 3, 6)[:k]
            value = m.log_p(arm, root, edge, gold)
            assert close(float(value.detach()), float(m.log_p(arm, root.detach().numpy(), edge.detach().numpy(), gold)))
            assert torch.autograd.gradcheck(lambda a, b: m.log_p(arm, a, b, gold), (root, edge))
    # marginals: in every tree each passage has exactly one parent
    for kind in (torch.float64, torch.float32):
        root = torch.tensor(rng.normal(0, 25, 6), dtype=kind, requires_grad=True)
        edge = torch.tensor(rng.normal(0, 25, (6, 6)), dtype=kind, requires_grad=True)
        m.tree_scores(root, edge, np.array([[0, 2, 3, 5]]))[0].backward()
        into = root.grad + edge.grad.sum(0)
        assert torch.allclose(into, torch.tensor([1, 0, 1, 1, 0, 1], dtype=kind), atol=1e-5)
    # MaxSim against loops
    t = [torch.nn.functional.normalize(torch.randn(n, 5), dim=-1) for n in (3, 1, 6, 4)]
    want = torch.tensor([[float((a @ b.T).max(1).values.mean()) for b in t] for a in t])
    assert torch.allclose(m.maxsim(t), want, atol=1e-6)
    print("torch: gradients, marginals and MaxSim")


def tiny(torch, transformers, folder):
    """A small random BERT cross-encoder laid out like the Kaggle dataset, and its hashes."""
    a1 = folder / "a1"
    a1.mkdir(parents=True)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", ".", *WORDS, *"abcdefghijklmnopqrstuvwxyz"]
    (a1 / "vocab.txt").write_text("\n".join(vocab) + "\n")
    tok = transformers.BertTokenizer(vocab={w: i for i, w in enumerate(vocab)})
    tok.save_pretrained(str(a1))
    config = transformers.BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                                     intermediate_size=32, num_labels=1)
    hashes = {}
    for i, tag in enumerate([None] + [f"{k}_s{s}" for k in ("evidence", "question_only") for s in range(3)]):
        torch.manual_seed(i)
        to = a1 if tag is None else folder / "models" / tag / "model"
        transformers.AutoModelForSequenceClassification.from_config(config).save_pretrained(str(to))
        if tag:
            hashes[tag] = m.sha(to / "model.safetensors")
    return a1, hashes


def test_model(torch, transformers, a1, rows):
    """Encoding in batches equals encoding alone, the question is masked, the start equals A1, and every arm can learn."""
    tok = transformers.AutoTokenizer.from_pretrained(str(a1))
    few = [r for h in "234" for r in rows if r["id"][0] == h][::1500][:8]
    data = m.tokenize(tok, few)
    base = transformers.AutoModelForSequenceClassification.from_pretrained(str(a1)).eval()
    first = {}
    for arm in m.ARMS:
        model = m.build_model(a1, arm, 0)
        together, alone = m.predict(model, data, False), [m.predict(model, [q], False)[0] for q in data]
        for (r1, e1), (r2, e2) in zip(together, alone):
            assert np.allclose(r1, r2, atol=1e-5) and np.allclose(e1, e2, atol=1e-4)
        ids, types = data[0]["pairs"][3]
        logit = base(input_ids=torch.tensor([ids]), token_type_ids=torch.tensor([types])).logits.item()
        assert abs(together[0][0][3] - logit) < 1e-5
        first[arm] = {k: v.clone() for k, v in model.state_dict().items()}
        model.eval()
        _, tokens = model.encode(data[0]["pairs"], 16, False)
        if arm != "unary":
            assert [len(t) for t in tokens] == [sum(p[1]) - 1 for p in data[0]["pairs"]]
        a = m.parse(["--epochs", "60", "--step-questions", "2"])
        with contextlib.redirect_stdout(io.StringIO()):
            m.LR, keep = 2e-3, m.LR
            curve = m.train(model, data, 0, a)
            m.LR = keep
        assert len(curve) == 60 * 4
        start, end = np.mean(curve[:4]), np.mean(curve[-4:])
        print(f"  {arm}: loss on 8 invented questions {start:.2f} -> {end:.2f}")
        assert end < start / 2, arm
    assert all(torch.equal(first["tree"][k], first[a][k]) for a in m.ARMS for k in ("proj", "u", "w", "bert.pooler.dense.weight"))
    # gradient accumulation changes memory, not the update
    ends = []
    for micro in ("1", "4"):
        model = m.build_model(a1, "tree", 0)
        for d in model.modules():
            if isinstance(d, torch.nn.Dropout):
                d.p = 0.0
        m.train(model, data, 0, m.parse(["--step-questions", "4", "--micro-questions", micro]))
        ends.append(model.state_dict())
    assert all(torch.allclose(ends[0][k], ends[1][k], atol=1e-5) for k in ends[0])


def test_end_to_end(rows, folder, a1, hashes, full):
    file = folder / "train.jsonl"
    file.write_text("\n".join(map(json.dumps, rows)) + "\n")
    m.DEV, m.OUT = "cpu", str(folder / "out")
    m.provision = lambda: (EXP, a1, folder / "models", file, hashes)
    with contextlib.redirect_stdout(io.StringIO()) as log_:
        r = m.main([] if full else ["--smoke"])
    out = Path(m.OUT + ("" if full else "_smoke"))
    assert json.loads((out / "results.json").read_bytes()) == r == m.analyze_folder(out)
    meta = json.loads((out / "run.json").read_bytes())
    record = json.loads((out / "allocation.json").read_bytes())
    assert meta["passes"]["comparators"] == len(meta["seeds"]) * sum(20 + sum(20 - t for t in range(q["hops"])) for q in record)
    assert meta["passes"]["training"] == len(m.ARMS) * len(meta["seeds"]) * 20 * meta["fitted_questions"]
    assert not r["parity"]["valid"]  # random models cannot reproduce exp26
    z = np.load(out / "potentials_tree_s0.npz")
    raw = {(x["model"], x["seed"]): x for x in map(json.loads, (out / "raw.jsonl").read_text().splitlines())}
    for i, q in enumerate(record[:20]):  # the saved potentials give the saved picks
        d = m.decode("tree", z["root"][i], z["edge"][i], tuple(sorted(q["chain"])))
        assert d["sets"] == raw["tree", 0]["sets"][i] and raw["tree", 0]["picks"][i] == d["sets"][q["hops"] - 2]
    print("end to end:", "full size," if full else "smoke,", "decision:", r["decision"], "|", len(log_.getvalue().splitlines()), "log lines")
    if full:
        print(json.dumps(dict(passes=meta["passes"], minutes=(meta["end"] - meta["start"]) / 60, exact=r["exact_set"], tests=r["tests"]), indent=1))


if __name__ == "__main__":
    test_trees()
    test_invariance()
    test_chain()
    test_scores()
    test_analysis()
    rows = invented_rows()
    test_selection(rows)
    parts = torch_parts()
    if parts:
        torch, transformers = parts
        m.DEV = "cpu"
        test_torch(torch)
        with tempfile.TemporaryDirectory() as tmp:
            a1, hashes = tiny(torch, transformers, Path(tmp))
            test_model(torch, transformers, a1, rows)
            test_end_to_end(rows, Path(tmp), a1, hashes, False)
            if "--full" in sys.argv:
                test_end_to_end(rows, Path(tmp), a1, hashes, True)
    print("all checks passed")
