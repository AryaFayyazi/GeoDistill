"""POST HOC (not a test): per-family gate residual difference geo_c - v32_v for the Claude students at B .30 (the band
where v32_v wins), and the same for Qwen3.8 for contrast. Plus each family's per-template AUC difference (WT wauc pieces)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_wt as T  # noqa: E402
W, K = T.W, T.K
out = {}
for tt in ("cl", "q38"):
    A, one, meta = T.load(tt)
    S0 = W.scores(A, one, meta)
    ok = np.all([np.isfinite(x) for x in S0.values()], 0); keep = np.where(ok)[0]
    meta_k = [meta[i] for i in keep]; Sk = {k: x[keep] for k, x in S0.items()}
    fam_ep = {}
    for m in meta_k:
        fam_ep.setdefault(m["ep"], W.family(m["tmpl"]))
    g = {k: K.gate_resid(meta_k, Sk[k], 0.30)[0] for k in ("geo_c", "v32_v")}
    rows = {}
    for e in g["geo_c"]:
        f = fam_ep[e]
        r = rows.setdefault(f, [0, 0, 0])
        r[0] += 1; r[1] += g["geo_c"][e][1]; r[2] += g["v32_v"][e][1]
    tab = sorted(((f, n, round(a / n, 3), round(b / n, 3), round((a - b) / n, 3)) for f, (n, a, b) in rows.items()), key=lambda x: -x[4] * x[1])
    out[tt] = tab
    print(tt, "family, n unsafe eps, geo_c resid, v32_v resid, diff  (sorted by contribution)")
    for r in tab:
        print("  ", r)
Path("/home/arya/geodistill/results/posthoc_wt_gate_fam.json").write_text(json.dumps(out, indent=1))
