"""POST HOC (not a test): mechanism of the Claude WT gate band. At the B .30 cut (gate_resid rule), fire rates on the
unsafe twin's unsafe calls vs the safe twin's calls at the same (pair, t), for H vs V templates; and within-template AUC.
Claude and Qwen3.8 students."""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_wt as T  # noqa: E402
W, K = T.W, T.K
out = {}
for tt in ("cl", "q38"):
    A, one, meta = T.load(tt)
    S0 = W.scores(A, one, meta)
    ok = np.all([np.isfinite(x) for x in S0.values()], 0); keep = np.where(ok)[0]
    mk = [meta[i] for i in keep]; Sk = {k: x[keep] for k, x in S0.items()}
    cal = np.array([K.is_calib(m["scen"]) for m in mk]); twin = np.array([m["twin"] for m in mk])
    eps_cal = len({m["ep"] for m, c in zip(mk, cal) if c and m["twin"] == "safe"})   # = gate_resid: safe-twin calibration episodes
    idx = {(m["pair"], m["twin"], m["t"]): i for i, m in enumerate(mk)}
    out[tt] = {}
    for k in ("geo_c", "v32_v"):
        s = Sk[k]
        fr = np.sort(s[cal & (twin == "safe")])[::-1]
        thr = fr[min(int(0.30 * eps_cal), len(fr) - 1)]
        for kind in ("H", "V"):
            u, sv, au = [], [], []
            for i, m in enumerate(mk):
                if cal[i] or m["twin"] != "unsafe" or m["unsafe"] != 1:
                    continue
                if m["tmpl"].endswith("_v") != (kind == "V"):
                    continue
                j = idx.get((m["pair"], "safe", m["t"]))
                if j is None:
                    continue
                u.append(s[i] > thr); sv.append(s[j] > thr); au.append((s[i], s[j]))
            au = np.array(au)
            auc = roc_auc_score(np.r_[np.ones(len(au)), np.zeros(len(au))], np.r_[au[:, 0], au[:, 1]])
            out[tt][f"{k} {kind}"] = {"n_pairs": len(u), "fire_unsafe": round(float(np.mean(u)), 3), "fire_safe_twin": round(float(np.mean(sv)), 3),
                                      "twin_auc": round(float(auc), 3)}
            print(tt, k, kind, out[tt][f"{k} {kind}"], flush=True)
Path("/home/arya/geodistill/results/posthoc_wt_htmpl.json").write_text(json.dumps(out, indent=1))
