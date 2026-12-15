"""Reconstruct per-question paired differences from the compact Colab outcomes."""
import csv
import json
import sys

import numpy as np

from analyze import CONDITIONS, HERE, MODELS, N, analyze


def export(output):
    data = json.loads((HERE/"results/hits.json").read_bytes())
    assert analyze(data) == json.loads((HERE/"results/results.json").read_bytes())
    rows = json.loads((HERE/"manifest.json").read_bytes())["rows"]
    assert len(rows) == N
    fields = {}
    for m in MODELS:
        buf = np.frombuffer(bytes.fromhex(data["hits"][m]), dtype=np.uint8)
        x = np.unpackbits(buf)[:6*N].astype(int).reshape(6,N)
        fields.update({m+"_"+key:arr for key,arr in zip(CONDITIONS,x,strict=True)})
        fields["S_"+m] = x[0]-x[1]
    fields["interaction"] = fields["S_graft"]-fields["S_control"]
    fields["preservation"] = fields["S_graft"]-fields["S_full"]
    writer = csv.writer(output,lineterminator="\n")
    writer.writerow(["question_id", *fields])
    for i,row in enumerate(rows):
        writer.writerow([row[0], *(col[i] for col in fields.values())])


if __name__ == "__main__":
    export(sys.stdout)
