#!/usr/bin/env python
"""Score of the WP2 plan (README), written before any fs, vw or hw student was scored. Development rows, mean of seeds 0, 1, 2, metric of the final test, every student at its best read-out over the three seeds.
python geo_wp2_score.py rule [tt=gm|qw] | PASS for a teacher if ga is above EVERY rival with the 95% interval above 0 (4,000 draws)
python geo_wp2_score.py dry | the same code on published students (g5 in the place of ga, no fs, vw, hw)"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_fin as F
F.OWN.update(ga=F.SET, fs=F.SET, fsvr=F.SET, vw=["q0"], hw=["harm"]); SD = [0, 1, 2]
BASE = ["ck", "harm", "q4", "v32", "lopdv", "lopdck"]; RIV = {"gm": ["gad4", "gad4vr", *BASE], "qw": ["soda4", "soda4vr", *BASE]}; NEW = {"gm": ["fs", "fsvr", "vw"], "qw": ["fs", "fsvr", "hw"]}
def main(mode, tts):
    R = {"mode": mode, "seeds": SD, "score": {}, "each seed": {}, "diff": {}, "PASS": {}}; me = "g5" if mode == "dry" else "ga"; riv = {t: RIV[t] + (NEW[t] if mode == "rule" else []) for t in tts}
    for t in tts:
        arms = list(dict.fromkeys([me, "g5"] + riv[t])); A, st, n, ok = F.prepare({"teachers": {t: arms}, "seeds": SD, "readout": {}}, True, False); one = st.ones(); D = st.draws(F.NB, np.random.default_rng(9700)); R[f"rows used {t}"] = {u: [int(k.sum()), len(k)] for u, k in ok.items()}; P, BS = {}, {}
        for a in arms:
            z = {r: F.fits(A, st, t, a, SD, q, n) for r, q in F.ros(a).items()}; s = {r: F.mean(st, f, *one) for r, f in z.items()}; b = max(s, key=lambda r: s[r]["total"][0]); P[a], BS[a] = s[b], F.mean(st, z[b], *D)
            R["score"][f"{t}_{a}"] = {"read-out": b, "own slots": round(float(s["own slots"]["total"][0]), 4), **{str(k): round(float(v[0]), 4) for k, v in s[b].items()}}; R["each seed"][f"{t}_{a}"] = [round(float(st.ev(f, *one)["total"][0]), 4) for f in z[b]]
        for a in arms:
            if a != me: R["diff"][f"{t} {me} - {a}"] = {k: [round(float(P[me][k][0] - P[a][k][0]), 4)] + [round(float(v), 4) for v in np.percentile(BS[me][k] - BS[a][k], [2.5, 97.5])] for k in ("total", "FE", "TSB")}
        R["PASS"][t] = bool(all(np.percentile(BS[me]["total"] - BS[a]["total"], 2.5) > 0 and P[me]["total"][0] > P[a]["total"][0] for a in riv[t]))
    for k in ("score", "each seed", "diff"):
        for x, v in R[k].items(): print(k, x, v)
    print("WP2", mode, "PASS" if mode == "rule" else "(dry run, no decision)", R["PASS"])
    if mode == "rule": Path(f"/home/arya/geodistill/results/geo_wp2_{''.join(tts)}_dev.json").write_text(json.dumps(R, indent=1))
if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[2:]); assert sys.argv[1] in ("rule", "dry"); main(sys.argv[1], [kw["tt"]] if "tt" in kw else ["gm", "qw"])
