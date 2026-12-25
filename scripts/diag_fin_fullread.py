"""Cause of the FIN result, second step (exploratory, used data only). GeoOPD read with EVERY question that it was trained on (no choice of read-out), against each rival
(a) with its locked read-out, (b) with its best read-out on the same data (hostile). Same metric and draws as geo_fin.py; seeds apart too."""
import json
import numpy as np
import geo_fin_lock as L, geo_fin as F
cfg = json.load(open("/home/arya/geodistill/results/geo_fin_config.json")); out = {}
for dev in (False, True):
    c = cfg if not dev else {**cfg, "teachers": {t: [a for a in v] for t, v in cfg["teachers"].items()}}; A, st, n, _ = F.prepare(c, dev, False); one, D = st.ones(), st.draws(F.NB, np.random.default_rng(9700)); o = out["final data" if not dev else "development"] = {}
    get = lambda tt, a, r, sd: (lambda ft: (F.mean(st, ft, *one), F.mean(st, ft, *D), [float(st.ev(x, *one)["total"][0]) for x in ft]))(F.fits(A, st, tt, a, sd, F.ros(a)[r], n))  # noqa: E731
    ow = get("own", "own", "own slots", (0,)); rw = F.ros("own"); bo = max(rw, key=lambda r: get("own", "own", r, (0,))[0]["total"][0]); oh = get("own", "own", bo, (0,))
    for tt, arms in cfg["teachers"].items():
        g = "gw" if tt == "cl" else "g5"; P, B, S = get(tt, g, "own slots", cfg["seeds"]); z = o[tt] = {"GeoOPD, all trained questions": round(float(P["total"][0]), 4), "seeds": [round(x, 4) for x in S], "minus": {}}
        ci = lambda Q, k="total": [round(float(P[k][0] - Q[0][k][0]), 4)] + [round(float(q), 4) for q in np.percentile(B[k] - Q[1][k], [2.5, 97.5])]  # noqa: E731
        for a in [a for a in arms if a != g] + ["own"]:
            if a == "own": x, h, b = ow, oh, bo
            else:
                x = get(tt, a, cfg["readout"][f"{tt}_{a}"], cfg["seeds"]); C = {r: F.mean(st, F.fits(A, st, tt, a, cfg["seeds"], q, n), *one)["total"][0] for r, q in F.ros(a).items()}; b = max(C, key=C.get); h = get(tt, a, b, cfg["seeds"])
            z["minus"][a] = {"locked read-out": ci(x), "FE": ci(x, "FE"), "TSB": ci(x, "TSB"), "its best read-out here": [b, *ci(h)]}
            print("final" if not dev else "dev", tt, a, z["minus"][a], flush=True)
        print("==", tt, z["GeoOPD, all trained questions"], z["seeds"], flush=True)
json.dump(out, open("/home/arya/geodistill/results/diag_fin_fullread.json", "w"), indent=1)
