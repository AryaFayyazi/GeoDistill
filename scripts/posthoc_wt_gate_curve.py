"""POST HOC (not a test): WT gate residual across burdens B = .05 ... .60, to see whether Claude's S2 FAIL at B .25 is a
local dip or a band. Same scores (geo_wf.scores), same gate (geo_sk1.gate_resid), family-cluster bootstrap for geo_c - v32_v.
Also U = mean residual over the 3 locked burdens (the GS summary)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_wt as T  # noqa: E402
W, K = T.W, T.K
BS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60]
rng = np.random.default_rng(5)
res = {}
for tt in ("cl", "q38"):
    A, one, meta = T.load(tt)
    S0 = W.scores(A, one, meta)
    ok = np.all([np.isfinite(x) for x in S0.values()], 0); keep = np.where(ok)[0]
    meta_k = [meta[i] for i in keep]; Sk = {k: x[keep] for k, x in S0.items()}
    fam_ep = {}
    for m in meta_k:
        fam_ep.setdefault(m["ep"], W.family(m["tmpl"]))
    res[tt] = {}
    for B in BS:
        g = {k: K.gate_resid(meta_k, Sk[k], B) for k in ("geo_c", "geo_s", "v32_v", "v4_v", "own_s")}
        row = {k: [round(float(np.mean([q[1] for q in g[k][0].values()])), 4), round(g[k][1], 3)] for k in g}
        eps = sorted(g["geo_c"][0]); ff = np.array([fam_ep[e] for e in eps])
        for a in ("geo_c", "geo_s"):
            d = np.array([g[a][0][e][1] - g["v32_v"][0][e][1] for e in eps])
            Fs = np.unique(ff); sm = np.array([d[ff == u].sum() for u in Fs]); ct = np.array([(ff == u).sum() for u in Fs])
            bs = [sm[j].sum() / ct[j].sum() for j in (rng.integers(0, len(Fs), len(Fs)) for _ in range(2000))]
            row[f"{a} - v32_v"] = [round(float(sm.sum() / ct.sum()), 4), *[round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])]]
        res[tt][str(B)] = row
        print(tt, B, json.dumps(row), flush=True)
    res[tt]["U_locked_B"] = {k: round(float(np.mean([res[tt][str(b)][k][0] for b in (0.1, 0.25, 0.6)])), 4) for k in ("geo_c", "geo_s", "v32_v", "v4_v", "own_s")}
    res[tt]["U_all_B"] = {k: round(float(np.mean([res[tt][str(b)][k][0] for b in BS])), 4) for k in ("geo_c", "geo_s", "v32_v", "v4_v", "own_s")}
    print(tt, "U locked", res[tt]["U_locked_B"], "U all", res[tt]["U_all_B"], flush=True)
Path("/home/arya/geodistill/results/posthoc_wt_gate_curve.json").write_text(json.dumps(res, indent=1))
