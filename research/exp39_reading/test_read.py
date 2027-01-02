"""Checks of read_exp39.py: four made-up outcomes with known marks, then exp38's saved picks in exp39's file format.
usage: python test_read.py exp38/design.json exp38/raw.jsonl labels.jsonl"""
import hashlib, json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
d38, r38, labels = (str(Path(a).resolve()) for a in sys.argv[1:4])
ARMS, SEL, CONDS = ("random", "decoy", "hard", "all"), ("iterative", "oneshot"), ("original", "rename_all", "rename_decoys", "rename_supports")

def write(folder, raw, design, valid=True):
    folder = Path(folder)
    (folder / "design.json").write_text(json.dumps(design))
    (folder / "raw.jsonl").write_text("".join(json.dumps(z) + "\n" for z in raw))
    (folder / "replay.json").write_text(json.dumps(dict(valid=valid)))
    sha = {n: hashlib.sha256((folder / n).read_bytes()).hexdigest() for n in ("design.json", "raw.jsonl", "replay.json")}
    (folder / "run.json").write_text(json.dumps(dict(smoke=False, sha256=sha)))

def run(folder, *extra):
    z = subprocess.run([sys.executable, "-I", str(HERE / "read_exp39.py"), str(folder), *extra], cwd=folder, capture_output=True, text=True)
    return z, json.loads((Path(folder) / "reading.json").read_bytes()) if (Path(folder) / "reading.json").exists() else None

def fake(gain, over, guard_gap):
    q = lambda i, **k: dict(id=f"q{i}", chain=[0, 1], group=i // 3, whole_file_group=i // 6, hops=2, unnamed=i % 3) | k
    design = dict(decoy=[q(i, decoys=[2]) for i in range(744)], guard=[q(i) for i in range(744, 2062)])
    base = dict(random=0.4, decoy=0.4 + over, hard=0.4 + over - gain, all=0.4 + over)
    rng, raw = np.random.default_rng(0), []
    for s in range(5):
        u, v = rng.random(744), rng.random(1318)
        for a in ARMS:
            for m in SEL:
                sets = lambda w, rate: [[0, 1] if z < rate else [0, 2] for z in w]
                raw.append(dict(arm=a, selector=m, seed=s, decoy=dict(picks={c: sets(u, base[a]) for c in CONDS}),
                                guard=dict(picks=dict(original=sets(v, 0.6 + (guard_gap if a == "decoy" else 0.0))))))
    return raw, design

for gain, over, gap, want in ((0.08, 0.08, 0.0, "supported"), (0.0, 0.08, 0.0, "rejected"), (0.08, 0.08, -0.08, "trade"),
                              (0.08, 0.0, 0.0, "inconclusive")):
    with tempfile.TemporaryDirectory() as t:
        write(t, *fake(gain, over, gap))
        z, out = run(t)
        assert z.returncode == 0 and out["decision"] == want, (want, z.stdout, z.stderr)
        assert abs(out["primary"]["group"]["decoy_minus_hard"]["mean"] - gain) < 0.01
        assert sum(v["decoy"]["n"] for v in out["by_unnamed"].values()) == 744
with tempfile.TemporaryDirectory() as t:
    raw, design = fake(0.08, 0.08, 0.0)
    write(t, [r for r in raw if (r["arm"], r["seed"]) != ("hard", 4)], design)
    z, out = run(t)
    assert z.returncode == 1 and "INCOMPLETE" in z.stdout
    write(t, raw, design, valid=False)
    assert run(t)[1]["decision"] == "void"
print("made-up outcomes: supported, rejected, trade, inconclusive, incomplete, void")

# exp38's saved picks as if they were the arms: every arm gets the same picks, so every contrast is zero
new = json.loads(Path(d38).read_bytes())["new"]
saved = {(z["model"], z["seed"]): z["picks"] for z in map(json.loads, Path(r38).read_text().splitlines())}
design = dict(decoy=[dict(q, unnamed=0) for q in new], guard=[dict(id="g", chain=[0, 1], group=0, whole_file_group=0, hops=2, unnamed=0)] * 1318)
raw = [dict(arm=a, selector=m, seed=s, decoy=dict(picks=saved[m, s % 3]), guard=dict(picks=dict(original=[[0, 1]] * 1318)))
       for a in ARMS for m in SEL for s in range(5)]
with tempfile.TemporaryDirectory() as t:
    write(t, raw, design)
    z, out = run(t, labels)
    assert z.returncode == 0 and out["decision"] == "rejected", (z.stdout, z.stderr)
    x = out["exploratory"]
    assert x["questions_with_a_usable_decoy"] == 245 and x["lenient"]["decoy_minus_hard"]["mean"] == 0.0
    assert all(out["checks"].values()), out["checks"]
    print(z.stdout)
print("exp38 picks: labels join the 744 questions, contrasts zero, all checks pass")
