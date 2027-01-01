"""Checks of exp38_kaggle.py (save as test_code.py in experiments/exp38_*/) without a GPU, the real models or the real MuSiQue file.

    python3 -B test_code.py [REPO/experiments]

The edits and the analysis need numpy only. With torch, transformers and safetensors installed, exp37 and then exp38 run end
to end on invented questions: tiny random models (the picks of exp38 must be those exp37 saved), then a planted selector
that only counts shared words. The invented questions and tiny models are those of exp37's test_code.py.
"""
import contextlib
import importlib.util
import io
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

with contextlib.suppress(ImportError):
    import torch  # noqa: F401 - before numpy, or some CPU builds do not find their own library

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
args = [a for a in sys.argv[1:] if not a.startswith("--")]
EXP = (Path(args[0]) if args else HERE.parent).resolve()
sys.argv = [sys.argv[0], str(EXP)]
sys.path[:0] = [str(HERE), *(str(EXP / n) for n in ("exp12_matched_control", "exp25_oracle_bridge", "exp26_answer_control", "exp37_name_swap"))]
import exp37_kaggle as y  # noqa: E402
import exp38_kaggle as m  # noqa: E402

spec = importlib.util.spec_from_file_location("test37", EXP / "exp37_name_swap/test_code.py")
t37 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t37)


def test_edits(rows):
    from data import chain, paragraphs_of

    pool, done = y.name_pool(rows), 0
    for r in rows:
        e = y.design(r, pool) if y.links(r) else dict(dropped="no_reference")
        if "dropped" in e or not e["decoys"]:
            continue
        done += 1
        ps, ch = paragraphs_of(r)[1], chain(r)
        got = {c: m.edit(y, r["question"], ps, e, ch, c) for c in m.CONDITIONS}
        count = lambda c, name, at: sum(y.has(got[c][1][i], name) for i in at)
        b, c, d = e["bridge"], e["control"], e["decoys"]
        with_b = sum(y.has(ps[i], b) for i in ch)
        assert not set(d) & set(ch)
        assert (count("rename_decoys", b, d), count("rename_decoys", c, d), count("rename_decoys", b, ch)) == (0, len(d), with_b)
        assert (count("rename_supports", b, d), count("rename_supports", b, ch), count("rename_supports", c, ch)) == (len(d), 0, with_b)
        # the two halves make up rename_all: no other passage holds the bridge
        for i in range(len(ps)):
            half = got["rename_decoys"][1][i] if i in d else got["rename_supports"][1][i]
            assert half == got["rename_all"][1][i], (r["id"], i)
        assert got["rename_supports"][0] == got["rename_all"][0] and got["rename_decoys"][0] == r["question"]
        rec = m.new_record(y, r, e | dict(id=r["id"], hops=len(ch), chain=ch, group=0, whole_file_group=0))
        assert rec["step"] == e["step_to"] and isinstance(rec["part_of_bridge_left"], bool)
    assert done > 300
    print("edits: rename_decoys and rename_supports are the two halves of rename_all on", done, "invented decoy questions")


def fake_names(effect, first=0.0, cost=0.05, n=744, seed=0):
    """effect: exact set the iterative selector loses when decoys and supports share a name; first: the same for one pass."""
    rng = np.random.default_rng(seed)
    new = [dict(id=f"q{i}", chain=[0, 1], decoys=[2], group=i // 3, whole_file_group=i // 6, hops=2 + i % 3,
                part_of_bridge_left=bool(i % 5 == 0), decoy_shares_a_support_title=bool(i % 4 == 0)) for i in range(n)]
    got = {}
    for s in m.SEEDS:
        u = rng.random(n)
        for sel, eff in (("iterative", effect), ("first_step", first), ("oneshot", first)):
            picks = {}
            for c in m.CONDITIONS:
                rate = 0.6 - eff * (c in ("original", "rename_all")) - cost * (c in ("rename_all", "rename_supports")) \
                    + cost * (c in ("rename_all", "rename_decoys"))
                picks[c] = [[0, 1] if v < rate else [0, 2] for v in u]
            got[sel, s] = picks
    return got, new


def test_analysis():
    for effect, first, want, from_picks in ((0.15, 0.0, "supported", True), (0.0, 0.0, "rejected", False),
                                            (0.15, 0.15, "supported", False), (0.05, 0.0, "inconclusive", True)):
        got, new = fake_names(effect, first)
        z = m.names_part(got, new, m.SEEDS)
        a = z["all"]
        assert (z["mark"], z["from_the_earlier_picks"]) == (want, from_picks), (effect, first, z["mark"], a["names_iterative"])
        assert abs(a["names_iterative"]["mean"] - effect) < 0.02 and abs(a["names_from_picks"]["mean"] - (effect - first)) < 0.02
        assert abs(a["draw_iterative"]["mean"] - effect) < 0.02 and set(z["slices"]) >= {"2hop", "renaming_leaves_no_word_of_the_bridge"}
        json.dumps(z, allow_nan=False)
    # a positive contrast that comes only from rename_all being hard: renaming the decoys gives nothing back
    got, new = fake_names(0.0, cost=0.0)
    for (sel, s), picks in got.items():
        picks["rename_all"] = [[0, 2] if i % 4 == 0 else p for i, p in enumerate(picks["rename_all"])]
    z = m.names_part(got, new, m.SEEDS)
    assert z["all"]["names_iterative"]["mean"] > m.NAME_MARK and z["mark"] == "inconclusive", z["all"]["names_iterative"]
    print("names: supported, rejected, inconclusive, and a cue already there at the first step")

    def fake_scores(new_q, rate, n, seed, hop):
        """rate[kind]: share of non-supports of that kind that the gold passage beats."""
        rng, record, scores = np.random.default_rng(seed), [], {s: [] for s in m.SEEDS}
        for i in range(n):
            h = hop(i)
            ch = list(range(h))
            non = list(range(h, 20))
            sampled = [sorted(rng.choice(non, 6, replace=False).tolist()) for _ in range(h)]
            decoys = sorted(rng.choice(non, 2, replace=False).tolist()) if rng.random() < 0.7 else []
            record.append(dict(hops=h, chain=ch, group=i // 2, passages=20, sampled=sampled, step=1, decoys=decoys, seen_elsewhere=non[::2]))
            z = [1.0]
            ever = set().union(*sampled)
            for j in non:
                kind = "rest" if j not in decoys else "new" if new_q else "here" if j in sampled[1] else "never" if j not in ever else "other"
                z.append(0.0 if rng.random() < rate.get(kind, 0.98) else 2.0)
            for s in m.SEEDS:
                scores[s].append(z if decoys else None)
        return scores, record

    for rate in (dict(here=0.97, never=0.70, other=0.9, new=0.68), dict(here=0.70, never=0.70, other=0.7, new=0.70),
                 dict(here=0.99, never=0.98, other=0.98, new=0.70)):
        tr, train = fake_scores(False, rate, 4000, 1, lambda i: 2 if i % 2 else 3)
        nv, new = fake_scores(True, rate, 3600, 2, lambda i: 2 if i % 2 else 3)
        new = [r for r in new if r["decoys"]]
        nv = {s: [v for v in nv[s] if v is not None] for s in m.SEEDS}
        z = m.coverage_part(dict(iterative=tr, oneshot=tr), dict(iterative=nv, oneshot=nv), train, new, m.SEEDS)["iterative"]
        assert not any(k.startswith("mark") for k in z) and z["questions_with_both"] > 0
        assert abs(z["coverage"] - (rate["here"] - rate["never"])) < 0.05, (rate, z["coverage"])
        assert abs(z["generalisation"] - (rate["never"] - rate["new"])) < 0.05, (rate, z["generalisation"])
        for k, want in (("decoy_here", rate["here"]), ("decoy_never", rate["never"]), ("new_decoy", rate["new"]), ("rest_never", 0.98)):
            assert abs(z["beaten_by_gold"][k]["mean"] - want) < 0.05, (k, z["beaten_by_gold"][k], want)
        json.dumps(z, allow_nan=False)
    print("coverage: sampled against never sampled, training against new, and errors on trained decoys")
    ok = dict(new=[], train=[], base=[])
    assert m.analyze([], ok, dict(valid=False))["decision"] == "incomplete"
    assert m.analyze([], ok, dict(valid=False, share_with_another_set=dict(a=0.02)))["decision"].startswith("void")


def run(module, flags):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        result = module.main(flags)
    return result, out.getvalue()


def repo_copy(folder):
    """The experiments folder's code and saved files, without exp37's results (the run on invented questions writes them)."""
    to = folder / "experiments"
    skip = shutil.ignore_patterns(".venv", "models", "data", "__pycache__", "*.safetensors", "*.pt")
    for name in ("exp12_matched_control", "exp19_evidence_controls", "exp25_oracle_bridge", "exp26_answer_control"):
        shutil.copytree(EXP / name, to / name, ignore=skip)
    (to / "exp37_name_swap").mkdir()
    shutil.copy(EXP / "exp37_name_swap/exp37_kaggle.py", to / "exp37_name_swap")
    return to


def both(rows, folder, a1, hashes):
    """exp37 and then exp38 on the same invented questions, models and scorer."""
    folder.mkdir()
    file = folder / "train.jsonl"
    file.write_text("\n".join(map(json.dumps, rows)) + "\n")
    exp = repo_copy(folder)
    y.DEV, y.OUT, y.TOLERANCE = "cpu", str(exp / "exp37_name_swap/results"), 1.0
    y.provision = lambda: (EXP, a1, folder.parent / "models", file, hashes)
    run(y, [])
    m.DEV, m.OUT = "cpu", str(folder / "out38")
    m.provision = lambda: (exp, a1, folder.parent / "models", file, hashes)
    return run(m, [])


def test_end_to_end(rows, folder, a1, hashes):
    import transformers
    from data import chain, paragraphs_of, query
    from safetensors.torch import load_file

    (results, log) = both(rows, folder / "tiny", a1, hashes)
    out = Path(m.OUT)
    load = lambda n: json.loads((out / n).read_bytes())
    meta, design = load("run.json"), load("design.json")
    raw = [json.loads(v) for v in (out / "raw.jsonl").read_text().splitlines()]
    assert len(raw) == 6 and not meta["failures"], meta["failures"]
    assert load("parity.json")["valid"] and max(load("parity.json")["share_with_another_set"].values()) == 0.0
    assert results["decision"] in ("supported", "rejected", "inconclusive") and set(results["coverage"]) >= set(m.MODELS)
    assert run(m, ["--analyze", str(out)])[0] == load("results.json") == json.loads(json.dumps(results))
    kept = (out / "raw.jsonl").read_text().splitlines()[:4]
    for z in raw[4:]:
        (out / f"done_{z['model']}_{z['seed']}.json").unlink()
    (out / "run.json").unlink()
    (out / "raw.jsonl").write_text("half a li")
    again = run(m, [])[0]
    assert len(load("run.json")["reused"]) == 4
    assert again == results and (out / "raw.jsonl").read_text().splitlines()[:4] == kept
    print("resume: four finished model-seed lines reused, same results")
    meta, raw = load("run.json"), [json.loads(v) for v in (out / "raw.jsonl").read_text().splitlines()]
    print("end to end:", len(design["new"]), "new decoy questions and", results["training_with_a_decoy"], "training questions with a decoy; the picks of",
          "original and rename_all equal exp37's; passes", meta["passes"])

    # scores and picks against a plain loop: one pair at a time, no cache, no batches
    by, tok = {q["id"]: q for q in rows}, transformers.AutoTokenizer.from_pretrained(str(a1))
    model = transformers.AutoModelForSequenceClassification.from_pretrained(str(a1)).eval()
    fit = m.fitted_questions(rows, EXP)
    for z in raw[:2]:
        model.load_state_dict(load_file(str(folder / "models" / f"{m.MODELS[z['model']]}_s{z['seed']}" / "model/model.safetensors")))

        def score(q, p):
            with torch.inference_mode():
                return model(**tok(q, p, truncation="only_first", max_length=512, return_tensors="pt")).logits.item()

        iterative = z["model"] == "iterative"
        at = [i for i, r in enumerate(design["train"]) if "dropped" not in r and r["decoys"]][:4]
        for i in at:
            r, e, ps = fit[i], design["train"][i], paragraphs_of(fit[i])[1]
            assert r["id"] == e["id"] and e["chain"] == chain(r)
            q = query(r["question"], [ps[j] for j in e["chain"][: e["step"]]]) if iterative else r["question"]
            want = [score(q, ps[j]) for j in [e["chain"][e["step"]], *(j for j in range(20) if j not in e["chain"])]]
            assert np.allclose(want, z["train_scores"][i], atol=1e-4)
        for i in (0, len(design["new"]) - 1):
            e = design["new"][i]
            for c in m.CONDITIONS:
                q, ps = m.edit(y, by[e["id"]]["question"], paragraphs_of(by[e["id"]])[1], y.design(by[e["id"]], m_pool(rows)), e["chain"], c)
                picked = []
                for _ in e["chain"]:
                    text = query(q, [ps[j] for j in picked]) if iterative else q
                    picked.append(max((j for j in range(20) if j not in picked), key=lambda j: score(text, ps[j])))
                if iterative:
                    assert picked == z["picks"][c][i], (c, i)
    print("scores and picks equal to a plain loop")
    assert run(m, [])[0] == load("results.json") and len(load("run.json")["reused"]) == 6
    smoke = run(m, ["--smoke"])[0]
    assert smoke["decision"] == "smoke: no decision" and '"mark' not in json.dumps(smoke) and "from_the_earlier" not in json.dumps(smoke)
    print("all six reused; a smoke run has no mark")

    # planted selector: counts shared words, and the iterative one reads the passages it picked
    class Lexical(y.Scorer):
        def load(self, tag):
            self.known = {}

        def __call__(self, pairs):
            words = lambda t: set(re.findall(r"\w+", t.lower()))
            self.passes["asked"] += len(pairs)
            return np.array([len(words(q) & words(p)) + int(y.order("tie", p)[:6], 16) / 16**6 for q, p in pairs])

    for q in rows:  # the question names the first passage; later ones are reached by the bridge only
        q["question"] = f"start{q['id']}x"
        first = q["paragraphs"][q["question_decomposition"][0]["paragraph_support_idx"]]
        first["paragraph_text"] += " " + q["question"]
    keep, y.Scorer = y.Scorer, Lexical
    results, _ = both(rows, folder / "lexical", a1, hashes)
    y.Scorer = keep
    a = results["names"]["all"]
    assert results["decision"] == "supported" and results["names"]["from_the_earlier_picks"]
    assert a["names_iterative"]["mean"] > m.NAME_MARK and abs(a["names_first_step"]["mean"]) < 0.02 and abs(a["names_oneshot"]["mean"]) < 0.02
    print("planted name follower:", {k: round(a[f"names_{k}"]["mean"], 3) for k in m.SELECTORS},
          "| coverage difference", round(results["coverage"]["iterative"]["coverage"], 3))


def m_pool(rows):
    """exp37's control names: from the questions it did not fit."""
    fitted = {r["id"] for r in m.fitted_questions(rows, EXP)}
    return y.name_pool([r for r in rows if r["id"] not in fitted])


if __name__ == "__main__":
    rows = t37.invented_rows()
    test_edits(rows)
    test_analysis()
    parts = t37.torch_parts()
    if parts:
        with tempfile.TemporaryDirectory() as tmp:
            a1, hashes = t37.tiny(*parts, Path(tmp))
            test_end_to_end(rows, Path(tmp), a1, hashes)
    print("all checks passed")
