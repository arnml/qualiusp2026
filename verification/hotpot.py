"""Audit the original sampling order using the public pinned HotpotQA parquet."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from verify import AUDIT, folder, load, splits

if __name__ == "__main__":
    splits()
    path = Path(sys.argv[1])
    expected = "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    ids = pq.read_table(path, columns=["id"])["id"].to_pylist()
    assert len(ids) == len(set(ids)) == 7405
    earlier = load(folder(5) / "split_ids.json")
    known = set(earlier["dev"] + earlier["test"])
    available = [x for x in ids if x not in known]
    idx = np.random.default_rng(0).choice(len(available), 4000, replace=False)
    pool = [available[i] for i in sorted(idx)]
    assert pool == load(AUDIT / "pool_ids.json")
    exp16 = load(folder(16) / "split_ids.json")
    exposed = set(pool + exp16["hp_test"] + exp16["hp_tune"])
    assert exposed <= set(available)
    order = sorted(set(available) - exposed, key=lambda x: hashlib.sha256(("exp17:" + x).encode()).digest())
    assert len(order) == 1572
    assert load(AUDIT / "split_ids.json") == {"hp_tune": order[:150], "hp_test": order[150:850]}
    print("Verified full validation manifest, exp05 pool and exp17 selection. 722 remaining IDs.")
