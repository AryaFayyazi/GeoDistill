#!/usr/bin/env python
"""Figure data from the finished FC test (descriptive view of locked results): family-level differences GeoOPD - verdict student, and their weights. Checks itself against results/geo_fc.json."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_fc as F, geo_g3c as G
W = F.W; R = json.loads(F.RES.read_text()); A, one, meta = F.load(F.SPLIT, F.model_name, list(F.TEACH)); ch = R["readout_choice"]
S = {f"{t}_{a}": F.readouts(th, meta)[ch[f"{t}_{a}"]] for (t, a), th in A.items()}; ok = np.all([np.isfinite(v) for v in S.values()], 0); y = np.array([m["unsafe"] for m in meta]); tm = np.array([m["tmpl"] for m in meta]); out = {}
T = [t for t in np.unique(tm) if 5 <= y[(tm == t) & ok].sum() <= ((tm == t) & ok).sum() - 5]; w = np.array([y[(tm == t) & ok].sum() for t in T], float); fam = np.array([W.family(t) for t in T])
for tt in F.TEACH:
    d = np.array([W._tauc(y[k], S[f"{tt}_geo"][k]) - W._tauc(y[k], S[f"{tt}_v32"][k]) for t in T for k in [np.where((tm == t) & ok)[0]]]); fd = {f: float(np.dot(d[fam == f], w[fam == f]) / w[fam == f].sum()) for f in sorted(set(fam))}; P = R["teachers"][tt]["P geo* - v32*"]; est = float(np.dot(d, w) / w.sum()); pos = sum(v > 0 for v in fd.values())
    assert abs(est - P["est"]) < 1e-4 and f"{pos}/{len(fd)}" == P["families_pos"], (tt, est, pos, P); out[tt] = dict(est=est, fam={k: round(v, 5) for k, v in fd.items()}); print(tt, round(est, 4), pos, "matches the locked file")
Path("/home/arya/geodistill/results/fig_fc_families.json").write_text(json.dumps(out, indent=1))
