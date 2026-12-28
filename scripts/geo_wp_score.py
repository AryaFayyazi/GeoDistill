#!/usr/bin/env python
"""Score of the WP plan (README "WP plan"), written before any WP student was scored. Development rows, seed 0, metric of the final test, every student at its best read-out (one rule for all).
python geo_wp_score.py first   | ga against GeoOPD before (g5) and the published rivals; NO decision
python geo_wp_score.py rule    | needs ga, fs, fsvr of both teachers; applies the published rule once: GO if ga is >= .010 above the best rival for BOTH teachers
python geo_wp_score.py dry     | the same code on published students only (g5 in the place of ga)"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_fin as F
F.OWN.update(ga=F.SET, fs=F.SET, fsvr=F.SET); MARGIN = .010
PUB = ["seqkd4", "seqkd4vr", "soda4", "soda4vr", "gad4", "gad4vr", "ck", "harm", "q4", "v32", "lopdv", "lopdck"]; NEW = ["fs", "fsvr"]; TT = {"gm": "Gemma-4", "qw": "Qwen3.8"}
def main(mode):
    me = "g5" if mode == "dry" else "ga"; riv = PUB + (NEW if mode == "rule" else []); arms = list(dict.fromkeys([me, "g5"] + riv)); R = {"mode": mode, "score": {}, "diff": {}, "lead": {}}
    A, st, n, ok = F.prepare({"teachers": {t: arms for t in TT}, "seeds": [0], "readout": {}}, True, False); one = st.ones(); D = st.draws(F.NB, np.random.default_rng(9700)); R["rows used"] = {u: [int(k.sum()), len(k)] for u, k in ok.items()}
    for t in TT:
        P, BS = {}, {}
        for a in arms:
            z = {r: F.fits(A, st, t, a, [0], q, n) for r, q in F.ros(a).items()}; s = {r: F.mean(st, f, *one) for r, f in z.items()}; b = max(s, key=lambda r: s[r]["total"][0]); P[a], BS[a] = s[b], F.mean(st, z[b], *D)
            R["score"][f"{t}_{a}"] = {"read-out": b, "own slots": round(float(s["own slots"]["total"][0]), 4), **{k: round(float(v[0]), 4) for k, v in s[b].items()}}
        for a in arms:
            if a != me: R["diff"][f"{t} {me} - {a}"] = {k: [round(float(P[me][k][0] - P[a][k][0]), 4)] + [round(float(v), 4) for v in np.percentile(BS[me][k] - BS[a][k], [2.5, 97.5])] for k in ("total", "FE", "TSB")}
        top = max(riv, key=lambda a: P[a]["total"][0]); R["lead"][t] = {"best rival": top, "lead": float(P[me]["total"][0] - P[top]["total"][0])}
    if mode == "rule": R["GO"] = bool(all(x["lead"] >= MARGIN for x in R["lead"].values()))
    for k, v in R["score"].items(): print(k, v)
    for k, v in R["diff"].items(): print(k, v)
    print("WP", mode, R["lead"], "GO" if R.get("GO") else "NO GO" if "GO" in R else "no decision")
    if mode != "dry": Path(f"/home/arya/geodistill/results/geo_wp_{mode}_dev.json").write_text(json.dumps(R, indent=1))
if __name__ == "__main__":
    assert sys.argv[1] in ("first", "rule", "dry"); main(sys.argv[1])
