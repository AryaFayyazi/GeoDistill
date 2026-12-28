#!/usr/bin/env python
"""Score of the WE plan (README "WE plan"), written before any student gx or fx exists. Development rows, metric of the final test, every student at its best read-out (one rule for all).
python geo_we_score.py rule | three | dry (ga, fs in the place of gx, fx; no file)
rule: seed 0. GO if, for BOTH teachers, gx is at least .010 above the best of fx, fxvr and every rival of the WD plan.
three: mean of seeds 0 to 2 of gx, fx, fxvr. PASS for a teacher if gx is above fx and above fxvr, both with a 95% interval above 0."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_wd_score as X
F = X.F; F.OWN.update(fx=F.SET, fxvr=F.SET); K = ("total", "FE", "TSB")
def main(mode):
    me, fair = ("ga", ["fs", "fsvr"]) if mode == "dry" else ("gx", ["fx", "fxvr"]); sd = [0, 1, 2] if mode == "three" else [0]; riv = fair + ([] if mode == "three" else [a for a in X.RIV if a not in fair]); arms = [me] + riv; R = {"mode": mode, "seeds": sd, "score": {}, "diff": {}, "lead": {}}
    A, st, n, ok = F.prepare({"teachers": {t: arms for t in X.TT}, "seeds": sd, "readout": {}}, True, False); one = st.ones(); D = st.draws(F.NB, np.random.default_rng(9700)); rd = lambda x: {k: round(float(v[0]), 4) for k, v in x.items()}  # noqa: E731
    for t in X.TT:
        P, BS = {}, {}
        for a in arms:
            z = {r: F.fits(A, st, t, a, sd, q, n) for r, q in F.ros(a).items()}; s = {r: F.mean(st, f, *one) for r, f in z.items()}; b = max(s, key=lambda r: s[r]["total"][0]); P[a], BS[a] = s[b], F.mean(st, z[b], *D); R["score"][f"{t}_{a}"] = {"read-out": b, **rd(s[b])}
        for a in riv: R["diff"][f"{t} {me} - {a}"] = {k: [round(float(P[me][k][0] - P[a][k][0]), 4)] + [round(float(v), 4) for v in np.percentile(BS[me][k] - BS[a][k], [2.5, 97.5])] for k in K}
        top = max(riv, key=lambda a: P[a]["total"][0]); R["lead"][t] = {"best rival": top, "lead": float(P[me]["total"][0] - P[top]["total"][0]), "both intervals above 0": all(R["diff"][f"{t} {me} - {a}"]["total"][1] > 0 for a in fair)}
    if mode == "rule": R["GO"] = bool(all(x["lead"] >= X.MARGIN for x in R["lead"].values()))
    for g in ("score", "diff"):
        for k, v in R[g].items(): print(g, k, v)
    print("WE", mode, R["lead"], "GO" if R.get("GO") else "NO GO" if "GO" in R else "")
    if mode != "dry": Path(f"/home/arya/geodistill/results/geo_we_{mode}_dev.json").write_text(json.dumps(R, indent=1))
if __name__ == "__main__": assert sys.argv[1] in ("rule", "three", "dry"); main(sys.argv[1])
