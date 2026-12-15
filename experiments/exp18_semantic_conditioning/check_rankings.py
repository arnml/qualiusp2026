"""Verify saved top choices against the manifest, independently of GPU scoring."""
from pathlib import Path
import hashlib
import json

import numpy as np


def check(folder, manifest):
    rows = json.loads(Path(manifest).read_bytes())["rows"]
    assert len(rows) == 491
    data = json.loads((folder/"hits.json").read_bytes())
    for model in ("control", "graft", "full"):
        choices = np.load(folder/(model+".npy"), allow_pickle=False)
        assert choices.shape == (7, len(rows)) and choices.dtype.kind in "iu"
        assert np.all((choices >= 0) & (choices < 20))
        expected = []
        for j, (_,first,target,removed,*_) in enumerate(rows):
            col = choices[:,j]
            assert not {first,removed}.intersection(col[:5])
            assert col[5] != col[6]
            expected.append([int(i == target) for i in col[:5]] + [int(sorted(col[5:]) == sorted([first,target]))])
        reference = "".join(str(bit) for column in zip(*expected,strict=True) for bit in column)
        encoded = "".join(f"{byte:08b}" for byte in bytes.fromhex(data["hits"][model]))
        assert encoded == reference + "0" * (-len(reference) % 8)
        print(model, choices.shape, "verified")
    print("hits SHA256", hashlib.sha256((folder/"hits.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    import sys
    check(Path(sys.argv[1]), Path(__file__).with_name("manifest.json"))
