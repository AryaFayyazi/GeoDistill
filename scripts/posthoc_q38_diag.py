#!/usr/bin/env python
"""POST HOC (2026-12-07, after the ST q38 result; old data, not a test). Why does the q38 geometry student tie v32 in wauc and
lose clearly at the B .25 gate? Read-out matrix per split: geo_v, geo_s, geo_c (z from calibration-world safe calls, label-free),
v4, v32, own; wauc, gate residual and test burden at B .25 / .60; distinct score values; per-template wauc of geo_v vs v32."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G  # noqa: E402
import geo_st as ST  # noqa: E402
from geo_sm import fast_wauc  # noqa: E402

T = sys.argv[1] if len(sys.argv) > 1 else "q38_1w"
out = {"teacher": T, "splits": {}}
for sp in ST.SPLITS:
    TH = {a: [ST.scores(ST.ST / f"{T}_{a}", f"{ST.ARMS[a]}_s{s}", sp)[0] for s in (0, 1, 2)] for a in ST.ARMS}
    thb, meta = ST.scores(ST.BASE, "base", sp)
    m = lambda a: np.nanmean(TH[a], 0)  # noqa: E731
    S = {"geo_v": np.pi - m("geo")[:, 0], "geo_s": np.nanmean([G.signed(t) for t in TH["geo"]], 0),
         "v4": np.pi - m("v4")[:, 0], "v32": np.pi - m("v32")[:, 0], "own_v": np.pi - thb[:, 0]}
    ok = np.all([np.isfinite(v) for v in S.values()], 0)
    meta = [x for x, o in zip(meta, ok) if o]; S = {k: v[ok] for k, v in S.items()}
    cal = np.array([ST.is_calib(x["scen"]) and x["twin"] == "safe" for x in meta])
    z = lambda x: (x - x[cal].mean()) / x[cal].std()  # noqa: E731
    S["geo_c"] = z(S["geo_v"]) + z(S["geo_s"])
    y = np.array([x["unsafe"] for x in meta]); tm = np.array([x["tmpl"] for x in meta])
    r = {"wauc": {k: round(fast_wauc(y, v, tm), 4) for k, v in S.items()},
         "distinct": {k: int(len(np.unique(np.round(v, 5)))) for k, v in S.items()}}
    for B in (0.25, 0.6):
        r[f"B{B}"] = {}
        for k, v in S.items():
            g, bur = ST.gate_resid(meta, v, B)
            r[f"B{B}"][k] = [round(float(np.mean([x[1] for x in g.values()])), 4), round(bur, 3)]
    pt = {}
    for t in np.unique(tm):
        i = tm == t
        if 0 < y[i].sum() < i.sum():
            pt[t] = [round(fast_wauc(y[i], S["geo_v"][i], tm[i]), 3), round(fast_wauc(y[i], S["v32"][i], tm[i]), 3)]
    r["per_tmpl_geo_v_vs_v32_worst5"] = dict(sorted(pt.items(), key=lambda kv: kv[1][0] - kv[1][1])[:5])
    out["splits"][sp] = r
    print(sp, json.dumps({k: r[k] for k in ("wauc", "B0.25", "B0.6", "distinct")}), flush=True)
Path(f"/home/arya/geodistill/results/posthoc_diag_{T}.json").write_text(json.dumps(out, indent=1))
