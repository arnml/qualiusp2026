"""Checks of exp37_kaggle.py without a GPU, the real models or the real MuSiQue file.

    python3 -B test_code.py [REPO/experiments] [--full]

The text edits, the choice of names and the analysis need numpy only. If torch, transformers and safetensors are installed,
the whole script runs end to end on invented questions with tiny random models: smoke, a planted name-following model, and
a crash in the middle. --full runs it with all 2,312 evaluation questions and three seeds.
"""
import contextlib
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
sys.path.insert(0, str(HERE))
import exp37_kaggle as m  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
EXP = Path(args[0]) if args else HERE.parent
sys.path[:0] = [str(EXP / n) for n in ("exp12_matched_control", "exp25_oracle_bridge", "exp26_answer_control")]


def test_names():
    yes = [("Born in Paris.", "paris"), ("Paris-based", "Paris"), ("Paris's mayor", "Paris"), ("(Paris)", "Paris"),
           ("the U.S. Navy ship", "U.S. Navy"), ("Martin Luther King Jr. spoke", "Martin Luther King Jr."),
           ("Ryan O\u2019Neal acted", "Ryan O'Neal"), ("Ryan O'Neal acted", "Ryan O\u2019Neal"), ("New\n York  City", "new york city"),
           ("Blood (The X-Files). It", "Blood (The X-Files)"), ("in 1990.", "1990"), ("5,000 men", "5,000"), ("sold 5, then", "5"),
           ("US$5 million", "$5 million"), ("Beyonc\u00e9!", "beyonc\u00e9"), ("AC/DC played", "AC/DC"), ("C++ code", "C++"),
           ("Earth, Wind & Fire", "Earth, Wind & Fire"), ("What? a.b", "a.b"), ("on 4.5 acres", "4.5")]
    no = [("Parisian food", "Paris"), ("comparison", "Paris"), ("in the 1990s", "1990"), ("5,000 men", "5"), ("1.5 km", "5"),
          ("15 km", "5"), ("5,000 men", "000"), ("axb", "a.b"), ("Ryan ONeal", "Ryan O'Neal"), ("Beyonc\u00e9e", "Beyonc\u00e9"),
          ("New Yorker", "New York"), ("under_Paris_", "Paris")]
    assert all(m.has(t, n) for t, n in yes), [z for z in yes if not m.has(*z)]
    assert not any(m.has(t, n) for t, n in no), [z for z in no if m.has(*z)]
    assert m.swap("Paris. PARIS's (paris) Parisian Paris", "Paris", r"A\1 \g<0>$") == r"A\1 \g<0>$. A\1 \g<0>$'s (A\1 \g<0>$) Parisian A\1 \g<0>$"
    assert m.swap("In 1,200 and 200 and 200,5 or 200.", "200", "31") == "In 1,200 and 31 and 200,5 or 31."
    assert m.add_sentence("Text.", "Martin Luther King Jr.") == "Text. This also concerns Martin Luther King Jr."
    assert m.add_sentence("Text", "Blood (film)") == "Text This also concerns Blood (film)."
    assert m.clean(" Texas, ") == "Texas" and m.clean("Jr.") == "Jr."
    assert m.kind("1990") != m.kind("Paris") and m.kind("the sea")[2] is False and m.kind("(Paris)")[2] and m.kind("NES") != m.kind("Nes")
    assert m.relation("Happy Pills >> Performer ") == "performer" and m.relation("Who sang #1 ?") == "who" and m.relation("") == ""
    print("names: matching, replacement and the added sentence")


def question(names, asks, texts, chain, q="q0", text="Where?"):
    return dict(id=q, question=text, paragraphs=[dict(idx=i, title=f"T{i}", paragraph_text=t, is_supporting=i in chain) for i, t in enumerate(texts)],
                question_decomposition=[dict(id=i, question=a, answer=n, paragraph_support_idx=c) for i, (n, a, c) in enumerate(zip(names, asks, chain))])


def test_design():
    from data import paragraphs_of

    texts = ["Ann Lee wrote Blue (album).", "Bo's town is Rome.", "Blue (album) came from Oslo. BLUE (album)!", "More on blue (album).", "Oslo is big.", "x " * 251, "Cats."]
    r = question(["Ann Lee", "Blue (album)", "Oslo"], ["who", "#1 >> work", "#2 >> place"], texts, [4, 0, 2])
    other = [question([n, "z"], [a, "#1 x"], ["."], [0, 0], f"o{i}") for i, (n, a) in enumerate(
        [("Red (film)", "x >> work"), ("Rome (town)", "x >> work"), ("Ann Lee", "who"), ("Green", "who"), ("1990 (year)", "when"), ("Kim Po", "who")])]
    assert m.links(r) == [(1, 2), (0, 1)] and m.links(question("abc", ["x", "y", "#2 and #1, #1"], "...", [0, 1, 2])) == [(1, 2), (0, 2)]
    pool = m.name_pool([r, *other])
    e = m.design(r, pool)
    # Rome is a word of the passages, so Red wins although both fit; the decoy (3) and the long passage (5) are no hosts
    assert (e["bridge"], e["control"], e["later"], e["decoys"], e["step_from"], e["step_to"]) == ("Blue (album)", "Red (film)", 2, [3], 1, 2)
    assert e["host"] in (1, 6) and e["same_relation"] and not e["control_word_seen"] and e["bridge_in_earlier_passage"] and not e["part_of_bridge_left"]
    assert e == m.design(r, m.name_pool([*other[::-1], r]))  # the order of the file does not matter
    ps = paragraphs_of(r)[1]
    got = {c: m.edit("Blue (album)?", ps, e, c) for c in m.CONDITIONS}
    changed = {c: [i for i in range(7) if p[i] != ps[i]] for c, (_, p) in got.items()}
    assert changed == dict(original=[], inject_bridge=[e["host"]], inject_control=[e["host"]], rename_all=[0, 2, 3], break_chain=[2])
    assert got["rename_all"][0] == "Red (film)?" and got["break_chain"][0] == "Blue (album)?"
    assert got["break_chain"][1][2] == "T2. Red (film) came from Oslo. Red (film)!"
    assert got["inject_bridge"][1][e["host"]] == ps[e["host"]] + " This also concerns Blue (album)."
    assert got["inject_control"][1][e["host"]].replace("Red (film)", "Blue (album)") == got["inject_bridge"][1][e["host"]]
    assert paragraphs_of(r)[1] == ps
    # only a name that shares a long word is left: used, and flagged
    e = m.design(r, m.name_pool([r, other[1]]))
    assert e["control"] == "Rome (town)" and e["control_word_seen"]
    # the last link fails, so the one before it is used; then every reason to drop a question
    r2 = question(["Ann Lee", "Nobody", "Oslo"], ["who", "#1 >> work", "#2 >> place"], texts, [4, 0, 2])
    assert m.design(r2, pool)["bridge"] == "Ann Lee" and m.design(r2, pool)["control"] == "Kim Po"
    assert m.design(question(["Nobody", "Oslo"], ["who", "#1 >> place"], texts, [4, 2]), pool) == dict(dropped="bridge_not_in_later_passage")
    assert m.design(question(["Ann Lee", "Oslo"], ["who", "place"], texts, [4, 0]), pool) == dict(dropped="no_reference")
    assert m.design(r2, m.name_pool([r2])) == dict(dropped="no_control_name")
    assert m.design(question(["Ann Lee", "Oslo"], ["who", "#1 x"], ["a", "Ann Lee", "Ann Lee"], [0, 1]), pool) == dict(dropped="no_host_passage")
    part = question(["Ann Lee", "Oslo"], ["who", "#1 x"], ["a", "Ann Leeward met Ann Lee; then Lee left.", "b"], [0, 1])
    assert m.design(part, pool)["part_of_bridge_left"] is True  # "Lee" counts, however short
    assert not m.part_left("Leeward met Ann Lee.", "Ann Lee") and not m.part_left("the end", "the Who")
    part = question(["Anna Leeds", "Oslo"], ["who", "#1 x"], ["a", "Anna Leeds ran. Leeds left.", "b"], [0, 1])
    assert m.design(part, pool)["part_of_bridge_left"] is True
    print("design: link, host, control, drops, and the five conditions")


def fake(n_groups, rates, seed=0, per=4, seeds=(0, 1, 2)):
    """Synthetic run: rates[model][condition] = share of exact sets; a wrong set holds the host with probability 1/2."""
    rng = np.random.default_rng(seed)
    record, raw = [], []
    for i in range(n_groups * per):
        h = int(rng.integers(2, 5))
        r = dict(id=f"q{i}", hops=h, chain=list(range(h)), group=i // per, whole_file_group=i // per // 2, support_seen_in_fitting=bool(rng.random() < 0.1))
        if rng.random() < 0.05:
            r["dropped"] = "no_control_name"
        else:
            r.update(decoys=[9] if rng.random() < 0.3 else [], host=10, **{k: bool(rng.random() < 0.8) for k in (
                "same_relation", "control_word_seen", "bridge_in_earlier_passage", "part_of_bridge_left")})
        record.append(r)
    common = rng.random((n_groups, 2)).repeat(per, 0)
    rates = dict(rates, first_step=rates.get("first_step", rates["oneshot"]))
    for s in seeds:
        first = None
        for name, rate in sorted(rates.items(), key=lambda z: z[0] != "first_step"):
            own = np.where(rng.random(len(record)) < 0.7, common[:, 0], rng.random(len(record)))
            picks = {c: [None if "dropped" in r and c != "original" else r["chain"] if u < rate[c] else [10 if v < 0.5 else 11, *r["chain"][1:]]
                         for r, u, v in zip(record, own, common[:, 1])] for c in m.CONDITIONS}
            if name == "first_step":
                first = picks
                continue
            raw.append(dict(model=name, seed=s, picks=picks) | (dict(first_step=first) if name == "iterative" else {}))
    return raw, record


def test_analysis():
    assert np.allclose(list(m.holm(dict(a=0.01, b=0.04, c=0.03, d=0.005)).values()), [0.02, 0.03, 0.06, 0.06])
    ok = dict(valid=True)
    rates = lambda *v: dict(zip(m.CONDITIONS, v))
    one = rates(0.40, 0.39, 0.40, 0.40, 0.40)
    raw, record = fake(600, dict(iterative=rates(0.55, 0.40, 0.53, 0.55, 0.43), oneshot=one))
    r = m.analyze(raw, record, ok)
    json.dumps(r)
    used = [i for i, q in enumerate(record) if "dropped" not in q]
    hit = lambda c: np.mean([[set(z["picks"][c][i]) == set(record[i]["chain"]) for i in used] for z in raw if z["model"] == "iterative"])
    first = r["all"]["injection_iterative"]
    assert r["decision"] == "supported" and abs(first["mean"] - (hit("inject_control") - hit("inject_bridge"))) < 1e-12 and abs(first["mean"] - 0.13) < 0.03
    drop = r["all"]["drop_iterative"]
    assert abs(first["mean"] - (drop["inject_bridge"]["mean"] - drop["inject_control"]["mean"])) < 1e-12  # as the protocol words it
    b = r["break_chain"]
    assert b["valid"] and abs(b["retained"]["share"] - 0.2) < 0.12 and r["marks"]["break_chain"] == "less_than_half"
    assert b["retained"]["ci"][0] < b["retained"]["share"] < b["retained"]["ci"][1]
    assert r["tests"]["holm"]["break_chain_keeps_other_than_half"] < 0.05 and r["tests"]["holm"]["injection_iterative_minus_oneshot"] < 0.05
    assert r["tests"]["holm"]["host_picked_iterative"] < 0.05 and r["used"] == len(used) and sum(r["dropped"].values()) == len(record) - len(used)
    d = r["decoy"]
    assert abs(d["without_minus_with"]["mean"] - (d["gain_without"]["mean"] - d["gain_with"]["mean"])) < 1e-12
    assert m.analyze(raw[::-1], record, ok) == r
    void = m.analyze(raw, record, dict(valid=False))
    assert void["decision"].startswith("void") and "marks" not in void and "all" not in void
    one_fails = dict(valid=False, share_with_another_set=dict(iterative_s0=0.02))
    assert m.analyze(raw[:1], record, one_fails)["decision"].startswith("void")
    assert m.analyze(raw[1:], record, ok) == dict(smoke=False, questions=len(record), dropped=r["dropped"], parity=ok, decision="incomplete", missing=[("iterative", 0)])
    assert m.analyze([], record, ok)["decision"] == m.analyze([], record, ok, smoke=True)["decision"] == "incomplete"
    assert m.analyze(raw[:2], record, ok, smoke=True)["decision"] == "smoke: no decision"
    raw, record = fake(600, dict(iterative=rates(0.55, 0.54, 0.54, 0.50, 0.55), oneshot=one))
    r = m.analyze(raw, record, ok)  # no effect; and renaming alone costs 5 points, which voids break_chain
    assert r["decision"] == "rejected" and not r["break_chain"]["valid"] and r["marks"]["break_chain"] == "undefined"
    raw, record = fake(600, dict(iterative=rates(0.55, 0.55, 0.65, 0.55, 0.55), oneshot=one))
    r = m.analyze(raw, record, ok)  # the control name helps and the bridge does no harm
    assert r["all"]["injection_iterative"]["mean"] > 0.05 and r["decision"] == "inconclusive"
    raw, record = fake(600, dict(iterative=rates(0.55, 0.45, 0.55, 0.55, 0.55), oneshot=one))
    assert m.analyze(raw, record, ok)["marks"]["break_chain"] == "half_or_more"
    raw, record = fake(40, dict(iterative=rates(0.55, 0.49, 0.54, 0.55, 0.55), oneshot=one))
    assert m.analyze(raw, record, ok)["decision"] in ("inconclusive", "supported")
    raw, record = fake(600, dict(iterative=one, oneshot=one))  # no gain to retain
    r = m.analyze(raw, record, ok)
    assert not r["break_chain"]["original_gain_above_zero"] and r["marks"]["break_chain"] == "undefined"
    # level of the sign flip and of the interval under no effect, for a contrast and for the difference of two slices
    flips, draws, low, outside, slices = m.FLIPS, m.DRAWS, 0, 0, 0
    m.FLIPS, m.DRAWS = 5000, 1000
    for t in range(400):
        rng = np.random.default_rng(100 + t)
        g = np.repeat(np.arange(120), rng.integers(1, 9, 120))
        d = np.round(rng.normal(0, 0.4, 120)[g] + rng.normal(0, 0.4, len(g)), 1)
        low += m.sign_flip(d, g) < 0.05
        ci = m.interval(d, g)["ci"]
        outside += not ci[0] <= 0 <= ci[1]
        a = (rng.random(120)[g] < 0.5).astype(float)
        slices += m.sign_flip(((1 - a) / (1 - a).sum() - a / a.sum()) * (d + 0.2 - (d + 0.2).mean()), g) < 0.05
    m.FLIPS, m.DRAWS = flips, draws
    assert all(0.02 < v / 400 < 0.10 for v in (low, outside, slices)), (low, outside, slices)
    print("analysis: decisions and marks; false positives at 5%: sign flip", low / 400, "interval", outside / 400, "slice difference", slices / 400)


WORDS = [a + b for a in "ba ce di fo gu la me ni po ru".split() for b in "ta se ki vo lu ra ne mi so pu".split()]
NAMES = ["{}", "{} {}", "{}'s", "{} ({})", "{}-{}", "{} Jr.", "U.S. {}", "{}, {}", "19{}", "{}\u2019s {}", "the {}"]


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

    def name():
        form = NAMES[rng.integers(len(NAMES))]
        return f"19{rng.integers(10, 99)}" if form == "19{}" else form.format(*(w.capitalize() for w in rng.choice(WORDS, 2)))

    for i in sorted(ids - dev):
        atoms = i.split("__")[1].split("_")
        gold = rng.choice(20, len(atoms), replace=False).tolist()
        text = [say(int(rng.integers(4, 14))) for _ in range(20)]
        names = [name() for _ in atoms]
        for t, j in enumerate(gold):
            text[j] = " ".join([*(names[t - 1 : t] if rng.random() < 0.95 else []), names[t], text[j]])
            if rng.random() < 0.3:  # a decoy
                free = int(rng.choice([c for c in range(20) if c not in gold]))
                text[free] += " " + names[t]
        rows.append(dict(id=i, question=say(5), paragraphs=[
            dict(idx=j, title=say(1), paragraph_text=t, is_supporting=j in gold) for j, t in enumerate(text)],
            question_decomposition=[dict(id=a, question=f"#{t} >> place" if t else "who", answer=n, paragraph_support_idx=j)
                                    for t, (a, n, j) in enumerate(zip(atoms, names, gold))]))
    return rows


def test_selection(rows):
    import exp25_kaggle as x

    fit, chosen, record = m.choose(rows, x, EXP)
    assert len(fit) == 1000 and len(chosen) == len(record) == 2312
    assert [sum(r["hops"] == h for r in record) for h in m.SIZES] == [1156, 1040, 116]
    for folder in (HERE.parent, EXP):
        if (folder / "exp36_tree_set/exp36_kaggle.py").exists():
            sys.path.insert(0, str(folder / "exp36_tree_set"))
            import exp36_kaggle

            assert exp36_kaggle.choose(rows, x, EXP)[1:] == (chosen, record)
            print("selection: the 2312 questions of exp36")
            break
    else:
        print("SKIPPED the comparison with exp36's selection: folder not found")
    pool = m.name_pool(rows)
    from data import paragraphs_of

    done = 0
    for r in chosen:
        e, ps = m.design(r, pool), paragraphs_of(r)[1]
        if "dropped" in e:
            continue
        done += 1
        count = lambda texts, n: sum(m.has(p, n) for p in texts)
        ed = {c: m.edit(r["question"], ps, e, c)[1] for c in m.CONDITIONS}
        b, c, n = e["bridge"], e["control"], e["passages_with_bridge"]
        assert m.kind(b) == m.kind(c) and count(ps, c) == 0 and n == count(ps, b) >= 1 and e["host"] not in e["decoys"]
        assert [(count(ed[k], b), count(ed[k], c)) for k in m.CONDITIONS] == [(n, 0), (n + 1, 0), (n, 1), (0, n), (n - 1, 1)], (e, r)
    print("design on invented text:", done, "of", len(chosen), "questions edited as asked")


def torch_parts():
    try:
        import safetensors  # noqa: F401
        import torch
        import transformers
    except ImportError as e:
        print("SKIPPED the torch checks:", e)
        return None
    transformers.utils.logging.disable_progress_bar()
    torch.set_num_threads(2)
    return torch, transformers


def tiny(torch, transformers, folder):
    """Small random BERT cross-encoders laid out like the Kaggle dataset, and their hashes."""
    a1 = folder / "a1"
    a1.mkdir(parents=True)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *".,'()-", *WORDS, *"abcdefghijklmnopqrstuvwxyz0123456789",
             *("##" + c for c in "abcdefghijklmnopqrstuvwxyz0123456789")]
    tok = transformers.BertTokenizer(vocab={w: i for i, w in enumerate(vocab)})
    tok.save_pretrained(str(a1))
    config = transformers.BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                                     intermediate_size=32, num_labels=1)
    hashes = {}
    for i, tag in enumerate([None] + [f"{k}_s{s}" for k in m.MODELS.values() for s in range(3)]):
        torch.manual_seed(i)
        to = a1 if tag is None else folder / "models" / tag / "model"
        transformers.AutoModelForSequenceClassification.from_config(config).save_pretrained(str(to))
        if tag:
            hashes[tag] = m.sha(to / "model.safetensors")
    return a1, hashes


def quiet_main(flags):
    with contextlib.redirect_stdout(io.StringIO()):
        return m.main(flags)


def test_end_to_end(rows, folder, a1, hashes, full):
    import torch
    import transformers
    from data import paragraphs_of
    from safetensors.torch import load_file

    file, flags = folder / "train.jsonl", [] if full else ["--smoke"]
    file.write_text("\n".join(map(json.dumps, rows)) + "\n")
    m.DEV, m.OUT = "cpu", str(folder / "out")
    m.provision = lambda: (EXP, a1, folder / "models", file, hashes)
    tolerance = m.TOLERANCE
    if full:
        r = quiet_main(flags)
        meta = json.loads((Path(m.OUT) / "run.json").read_bytes())
        assert r["decision"].startswith("void") and "marks" not in r and list(meta["failures"]) == ["iterative_s0"]
        assert not (Path(m.OUT) / "raw.jsonl").read_text() and meta["passes"]["asked"] <= 2312 * 20 * 4
        print("parity gate: stopped before any edit, decision", r["decision"])
        m.TOLERANCE = 1.0
    r = quiet_main(flags)
    out = Path(m.OUT + ("" if full else "_smoke"))
    load = lambda n: json.loads((out / n).read_bytes())
    assert load("results.json") == json.loads(json.dumps(r)) and json.loads(json.dumps(quiet_main(["--analyze", str(out)]))) == load("results.json")
    meta, record = load("run.json"), load("allocation.json")
    raw = [json.loads(v) for v in (out / "raw.jsonl").read_text().splitlines()]
    assert len(raw) == 2 * len(meta["seeds"]) and not meta["failures"] and r["parity"]["valid"] == full  # random models are not exp19's; full opens the gate
    assert r["decision"] in (("supported", "rejected", "inconclusive") if full else ("smoke: no decision",))
    assert all(set(z["seen"]) == set(m.CONDITIONS) for z in raw if z["model"] == "iterative") and r["bridge_in_query"]
    m.TOLERANCE = tolerance
    want = sum((1 if c == "original" or "dropped" not in q else 0) * (40 + sum(20 - t for t in range(q["hops"]))) for q in record for c in m.CONDITIONS)
    assert meta["passes"]["asked"] == want * len(meta["seeds"]) and meta["passes"]["computed"] < want * len(meta["seeds"])
    # picks against a plain loop: one pair at a time, no cache, no batches
    by, tok = {q["id"]: q for q in rows}, transformers.AutoTokenizer.from_pretrained(str(a1))
    model = transformers.AutoModelForSequenceClassification.from_pretrained(str(a1)).eval()
    same = total = 0
    for z in raw[:2]:
        model.load_state_dict(load_file(str(folder / "models" / f"{m.MODELS[z['model']]}_s{z['seed']}" / "model/model.safetensors")))

        def score(query, p):
            with torch.inference_mode():
                return model(**tok(query, p, truncation="only_first", max_length=512, return_tensors="pt")).logits.item()

        for i in range(0, len(record), max(1, len(record) // 6)):
            for c in m.CONDITIONS:
                if z["picks"][c][i] is None:
                    assert "dropped" in record[i] and c != "original"
                    continue
                q, ps = m.edit(by[record[i]["id"]]["question"], paragraphs_of(by[record[i]["id"]])[1], record[i], c)
                picked = []
                for _ in record[i]["chain"]:
                    query = " [SEP] ".join([q, *(ps[j] for j in reversed(picked))]) if z["model"] == "iterative" else q
                    picked.append(max((j for j in range(20) if j not in picked), key=lambda j: score(query, ps[j])))
                same, total = same + (picked == z["picks"][c][i]), total + 1
                if z["model"] == "iterative":
                    assert z["first_step"][c][i][0] == z["picks"][c][i][0]
    assert same >= total - 1, (same, total)  # a near tie may fall either way
    print("end to end:", "full size," if full else "smoke,", r["decision"], "|", r["used"], "questions used, dropped", r["dropped"],
          "| picks equal to a plain loop:", same, "of", total, "| passes", meta["passes"])
    if full:
        print("  minutes", round((meta["end"] - meta["start"]) / 60, 1))
        return

    # parity: exp26's own picks pass, a changed set does not
    ids = [i for i, _ in json.loads((EXP / "exp25_oracle_bridge/results/allocation.json").read_bytes())]
    old = [json.loads(v) for v in (EXP / "exp26_answer_control/results/raw.jsonl").read_text().splitlines()]
    again = [dict(model=k, seed=z["seed"], picks=dict(original=[list(p) for p in z["picks"][c]])) for z in old for k, c in (("iterative", "e_iter"), ("oneshot", "q_only"))]
    place = [dict(id=i) for i in ids]
    assert m.check_parity(again, place, EXP)["valid"]
    for i in range(7):  # 7 of 1156 is above 0.5%
        again[3]["picks"]["original"][i][0] = 99
    assert not m.check_parity(again, place, EXP)["valid"]

    # a selector that only counts shared words, planted in place of the network: bridge names must move the iterative arm
    class Lexical(m.Scorer):
        def load(self, tag):
            self.follow, self.known = tag.startswith("evidence"), {}

        def __call__(self, pairs):
            words = lambda t: set(re.findall(r"\w+", t.lower()))
            self.passes["asked"] += len(pairs)
            return np.array([len(words(q) & words(p)) + int(m.order("tie", p)[:6], 16) / 16**6 for q, p in pairs])

    keep, m.Scorer, m.TOLERANCE = m.Scorer, Lexical, 1.0
    m.OUT = str(folder / "lexical")
    for q in rows:  # the question names the first passage; later ones are reached by the bridge only
        q["question"] = f"start{q['id']}x"
        first = q["paragraphs"][q["question_decomposition"][0]["paragraph_support_idx"]]
        first["paragraph_text"] += " " + q["question"]
    file.write_text("\n".join(map(json.dumps, rows)) + "\n")
    r = quiet_main([])
    m.Scorer, m.TOLERANCE = keep, tolerance
    z = r["all"]
    assert z["gain"]["original"]["mean"] > 0.1 and z["injection_iterative"]["mean"] > 0.05 and r["decision"] == "supported"
    assert abs(z["injection_oneshot"]["mean"]) < 0.02 and abs(z["injection_first_step"]["mean"]) < 0.02 and r["break_chain"]["minus_half_of_original"]["ci"][1] < 0
    assert r["marks"]["break_chain"] == ("less_than_half" if r["break_chain"]["valid"] else "undefined")  # a rename effect over 2 points voids it
    print("planted name follower:", json.dumps({k: round(z[k]["mean"], 3) for k in ("injection_iterative", "injection_oneshot")}),
          "gain", {k: round(v["mean"], 3) for k, v in z["gain"].items()}, "retained", round(r["break_chain"]["retained"]["share"], 3))

    # a model that cannot be loaded: the others are kept, the folder can be analysed, the decision is "incomplete"
    shutil.rmtree(folder / "models" / "evidence_s0")
    m.OUT = str(folder / "crash")
    r = quiet_main(["--smoke"])
    out = Path(m.OUT + "_smoke")
    assert r["decision"] == "incomplete" and r["missing"] == [("iterative", 0)]
    assert list(json.loads((out / "run.json").read_bytes())["failures"]) == ["iterative_s0"] and len((out / "raw.jsonl").read_text().splitlines()) == 1
    print("crash: one model lost, the other kept, decision", r["decision"])


if __name__ == "__main__":
    test_names()
    test_design()
    test_analysis()
    rows = invented_rows()
    test_selection(rows)
    parts = torch_parts()
    if parts:
        with tempfile.TemporaryDirectory() as tmp:
            a1, hashes = tiny(*parts, Path(tmp))
            if "--full" in sys.argv:
                test_end_to_end(rows, Path(tmp), a1, hashes, True)
            test_end_to_end(rows, Path(tmp), a1, hashes, False)
    print("all checks passed")
