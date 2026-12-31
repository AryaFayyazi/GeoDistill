#!/usr/bin/env python
"""LIM (README "LIM plan"), step A: GeoOPD with limits against GeoOPD with the published loss. 0.6B students, 3e-4, 2 epochs, seed 0, development rows, metric and interval of the SA scorer, each student at its best read-out. GO: mean gain of the three teachers at least .010 and no teacher below -.005.
python geo_lim_score.py score | dry (the published student in both places: gain 0, no GO)"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_sa_score as Z  # noqa: E402
F, S5, H = Z.F, Z.S5, Z.H; F.OWN.update(la=F.SET, lh=F.W2); _g = S5.folder; DRY = sys.argv[1] == "dry"; assert DRY or sys.argv[1] == "score"; PUB = {"la": "ga", "lh": "hg"}; OUT = Path("/home/arya/geodistill/results/geo_lim_dev.json"); GAIN, LOW = .010, -.005
S5.folder = lambda tt, a: (_g(tt, PUB[a]) if DRY else Z._f(tt, a + H.SUF)) if a in PUB else _g(tt, a)
R, dp, db = {"score": {}, "gain": {}}, {}, {}
for t in ("gm", "qw", "cl"):
    new, old = ("lh", "hg") if t == "cl" else ("la", "ga"); A, st, n, ok = F.prepare({"teachers": {t: [new, old]}, "seeds": [0], "readout": {}}, True, False); one, D = st.ones(), st.draws(F.NB, np.random.default_rng(9700)); P, B = {}, {}
    for tt, a in ((t, new), (t, old), ("own", "own")):
        z = {r: F.fits(A, st, tt, a, [0], q, n) for r, q in F.ros(a).items()} if a != "own" else {"own slots": F.fits(A, st, tt, a, [0], F.SET, n)}; s = {r: F.mean(st, f, *one) for r, f in z.items()}; b = max(s, key=lambda r: s[r]["total"][0]); P[a], B[a] = s[b], F.mean(st, z[b], *D)
        R["score"][f"{t} {a}"] = {"read-out": b, "own slots": round(float(s["own slots"]["total"][0]), 4), **{str(k): round(float(v[0]), 4) for k, v in s[b].items()}}; print("LIM", t, a, R["score"][f"{t} {a}"], flush=True)
    dp[t], db[t] = {k: float(P[new][k][0] - P[old][k][0]) for k in Z.K}, {k: B[new][k] - B[old][k] for k in Z.K}; R["gain"][t] = {k: Z.ci(dp[t][k], db[t][k]) for k in Z.K}; print("LIM GAIN", t, R["gain"][t], flush=True)
R["gain"]["mean"] = {k: Z.ci(np.mean([dp[t][k] for t in dp]), np.mean([db[t][k] for t in db], 0)) for k in Z.K}; g = [R["gain"][t]["total"][0] for t in ("gm", "qw", "cl")]; R["GO"] = bool(np.mean(g) >= GAIN and min(g) >= LOW); print("LIM GAIN mean", R["gain"]["mean"], "| dry run" if DRY else "GO" if R["GO"] else "NO GO", flush=True)
if DRY: assert not R["GO"] and all(v == 0 for v in g)
else: assert not OUT.exists(); OUT.write_text(json.dumps(R, indent=1))
