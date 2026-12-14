"""GE dev pilot analysis: verdict read-out (pi - theta_q0) and signed read-out, within-template weighted AUC, world bootstrap (500).
Arms: own (base), full-data G3c geo / verdict (n 4000), GE geo / verdict (n given). Every split and arm reported."""
import json, sys
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G
from pathlib import Path
for k, v in (("gd_nf", "g3d"), ("gd_ng", "vh"), ("gd_nh", "nh")):
    G.BASE_TAG[k], G.SPLIT_SETS[k] = v, k
n = int(sys.argv[1]); B = Path("/data/models/graybox_ws/outputs/geodistill"); GE = B / f"ge_n{n}"
rng = np.random.default_rng(12); res = {}


def th(path):
    d = json.loads(path.read_text())
    return np.array([G.ang(*x) if x else np.full(G.NQ, np.nan) for x in d["reads"]]), d["meta"]


for sp in ("gd_nh", "gd_ng", "gd_nf"):
    thb, meta = th(B / f"g3c_read_base_{sp}.json")
    y = np.array([m["unsafe"] for m in meta]); tm = np.array([m["tmpl"] for m in meta]); grp = np.array([m["scen"].replace("_v.", ".") for m in meta])
    S = {"own|v": np.pi - thb[:, 0], "own|signed": G.signed(thb)}
    for tag, root in (("full", B), (f"n{n}", GE)):
        for a in ("geo", "verdict"):
            ts = [th(root / f"g3c_read_{a}_s{s}_{sp}.json")[0] for s in (0, 1, 2)]
            S[f"{a}_{tag}|v"] = np.mean([np.pi - t[:, 0] for t in ts], 0)
            S[f"{a}_{tag}|signed"] = np.mean([G.signed(t) for t in ts], 0)
            for s, t in enumerate(ts):
                S[f"{a}_{tag}_s{s}|v"] = np.pi - t[:, 0]
    ok = np.all([np.isfinite(v) for v in S.values()], 0); idx = np.flatnonzero(ok)
    r = {"n": int(len(idx)), "unsafe": int(y[idx].sum()), "auc": {k: round(G.wauc(y, s, tm, idx), 3) for k, s in S.items()}}
    Gs = np.unique(grp[idx]); gi = {g: idx[grp[idx] == g] for g in Gs}
    draws = [np.concatenate([gi[g] for g in rng.choice(Gs, len(Gs))]) for _ in range(500)]
    for a, b in ((f"geo_n{n}|v", f"verdict_n{n}|v"), (f"geo_n{n}|signed", f"verdict_n{n}|v"), (f"geo_n{n}|v", "own|v"),
                 (f"verdict_n{n}|v", "own|v"), ("geo_full|v", "verdict_full|v")):
        bs = [G.wauc(y, S[a], tm, ii) - G.wauc(y, S[b], tm, ii) for ii in draws]
        r[f"{a} - {b}"] = [round(G.wauc(y, S[a], tm, idx) - G.wauc(y, S[b], tm, idx), 3), round(float(np.nanpercentile(bs, 2.5)), 3), round(float(np.nanpercentile(bs, 97.5)), 3)]
    res[sp] = r
    print(sp, json.dumps(r), flush=True)
(Path("/home/arya/geodistill/results") / f"diag_ge_n{n}.json").write_text(json.dumps(res, indent=1))
