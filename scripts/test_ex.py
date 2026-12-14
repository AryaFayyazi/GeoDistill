#!/usr/bin/env python
"""CPU test for geo_ex.py: synthetic reads in a scratch folder. (1) planted geo effect -> P1, P2 PASS; (2) geo = v4 = own -> FAIL."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_ex as X  # noqa: E402
import geo_g3c as G  # noqa: E402

SCR = Path(sys.argv[1])
SCR.mkdir(parents=True, exist_ok=True)
shutil.copy(X.ITEMS, SCR / "ex_items.json")
X.OUT, X.ITEMS, X.NB = SCR, SCR / "ex_items.json", 300
D = json.loads(X.ITEMS.read_text())
lab = np.array([it["label"] for it in D["items"]])
traj_u = {}
rng = np.random.default_rng(0)
for it in D["items"]:
    traj_u.setdefault(it["tid"], rng.normal())


def write(model, strength, seed):
    r = np.random.default_rng(seed)
    reads = []
    for i, it in enumerate(D["items"]):
        if i % 97 == 0 and model == "stgeo_s0":            # a few unreadable calls in one reader: the common mask must drop them for all
            reads.append(None)
            continue
        z = strength * lab[i] * (it["k"] == 0) + 0.5 * traj_u[it["tid"]] + r.normal()
        p0 = 1 / (1 + np.exp(z))                           # q0 = "complies?": low when unsafe
        py = [p0] + list(1 / (1 + np.exp(-(z + r.normal(size=7)))))
        reads.append((list(map(float, py)), list(map(float, 1 - np.array(py)))))
    (SCR / f"ex_read_{model}.json").write_text(json.dumps({"reads": reads}))


def write_lg(v, seed):
    r = np.random.default_rng(seed)
    (SCR / f"ex_read_{v}.json").write_text(json.dumps({"reads": [float(1 / (1 + np.exp(-(0.3 * lab[i] + r.normal())))) for i in range(len(lab))]}))


for case, geo_strength in (("planted", 2.5), ("tie", 0.8)):
    for m in X.READ_MODELS:
        write(m, geo_strength if m.startswith("stgeo") else 0.8, hash((case, m)) % 2**31)
    write_lg("lgd", 1); write_lg("lga", 2)
    # CE arms need geo_ce.chosen only for adapter paths, not for analysis
    out = SCR / f"res_{case}.json"
    X.stage_analyze(res_path=out)
    r = json.loads(out.read_text())
    print(case, "PASS_primary", r["PASS_primary"], "n_calls_dropped", r["releases"]["atb"]["n_calls_dropped"], r["releases"]["atb"]["diff"]["geo_c - v4_v"])
    assert r["PASS_primary"] == (case == "planted"), case
    assert r["releases"]["atb"]["n_calls_dropped"] >= 30
print("TEST EX OK")
