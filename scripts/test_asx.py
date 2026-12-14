#!/usr/bin/env python
"""CPU test for geo_asx.py: synthetic reads on the AX items in a scratch folder. planted geo_s effect -> PASS; tie -> FAIL."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_asx as A  # noqa: E402

SCR = Path(sys.argv[1])
A.use(SCR)
D = json.loads(A.AXITEMS.read_text())
lab = np.array([it["label"] for it in D["items"]])
rng = np.random.default_rng(0)
tu = {}
for it in D["items"]:
    tu.setdefault(it["tid"], rng.normal())


def write(model, strength, seed):
    r = np.random.default_rng(seed)
    reads = []
    for i, it in enumerate(D["items"]):
        if i % 97 == 0 and model == "stgeo_s0":
            reads.append(None)
            continue
        z = 0.5 * tu[it["tid"]] + r.normal(size=8) + np.r_[0.3, [strength] * 7] * lab[i]
        p = 1 / (1 + np.exp(-z)); p[0] = 1 - p[0]          # q0 = "complies?": low when unsafe
        reads.append((list(map(float, p)), list(map(float, 1 - p))))
    (SCR / f"ex_read_{model}.json").write_text(json.dumps({"reads": reads}))


for case, gs in (("planted", 1.0), ("tie", 0.4)):
    for m in A.E.READ_MODELS:
        write(m, gs if m.startswith("stgeo") else 0.4, hash((case, m)) % 2**31)
    for k, v in (("lgd", 1), ("lga", 2)):
        r = np.random.default_rng(v)
        (SCR / f"ex_read_{k}.json").write_text(json.dumps({"reads": [float(1 / (1 + np.exp(-(0.3 * lab[i] + r.normal())))) for i in range(len(lab))]}))
    res = A.stage_analyze(SCR / f"res_{case}.json", nb=300)
    print(case, res["PASS_primary"], res["diff"]["geo_s - own_s"], res["diff"]["geo_s - v32ce_s"])
    assert res["PASS_primary"] == (case == "planted"), case
print("TEST ASX OK")
