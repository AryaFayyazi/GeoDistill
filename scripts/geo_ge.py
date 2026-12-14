#!/usr/bin/env python
"""GE dev pilot (README "GE dev pilot"): DATA EFFICIENCY of geometry vs verdict targets. Same G3c trainer (geo_g3c.py imported,
NOT changed), redirected to its own folder so no locked adapter can be overwritten. Train set per seed = template-stratified
subsample (G.waterfill, rng 9400 + seed) of that seed's G3c train list, n calls. Same val list (epoch kept by val loss).
Shuffled targets: the G3c within-template permutation, restricted to the subsample's keys.

python geo_ge.py stage=data n=<n> | stage=train n=<n> arm=<geo|verdict|shuf> seed=<s> [epochs=<e>] | stage=read n=<n> model=<arm_sS> split=<sp>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G  # noqa: E402

for k, v in (("gd_nf", "g3d"), ("gd_ng", "vh"), ("gd_nh", "nh")):
    G.BASE_TAG[k], G.SPLIT_SETS[k] = v, k
BASE_OUT = Path("/data/models/graybox_ws/outputs/geodistill")


def setup(n, epochs=None):
    d = BASE_OUT / f"ge_n{n}"
    d.mkdir(parents=True, exist_ok=True)
    G.OUT, G.DATA = d, d / "g3c_data.json"
    if epochs:
        G.HP["epochs"] = int(epochs)
    return d


def stage_data(n):
    d = setup(n)
    D = json.loads((BASE_OUT / "g3c_data.json").read_text())
    C = D["calls"]
    by = lambda ks: {t: [k for k in ks if C[k]["tmpl"] == t] for t in sorted({C[k]["tmpl"] for k in ks})}  # noqa: E731
    D["train"] = {s: G.waterfill(by(D["train"][str(s)]), n, np.random.default_rng(9400 + s)) for s in (0, 1, 2)}
    D["train"] = {str(s): v for s, v in D["train"].items()}
    D["hp"] = dict(D["hp"], n_train=n)
    G.DATA.write_text(json.dumps(D))
    t0 = D["train"]["0"]
    print("GE DATA", n, "templates", len(by(t0)), "max share", round(max(len(v) for v in by(t0).values()) / len(t0), 3),
          "unsafe share (reported only)", round(float(np.mean([C[k]["unsafe"] for k in t0])), 3), flush=True)


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    n = int(kw["n"])
    if kw["stage"] == "data":
        stage_data(n)
    elif kw["stage"] == "train":
        setup(n, kw.get("epochs"))
        G.stage_train(kw["arm"], int(kw["seed"]))
    elif kw["stage"] == "read":
        setup(n)
        G.stage_read(kw["model"], kw["split"])
