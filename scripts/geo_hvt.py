#!/usr/bin/env python
"""HVT: the one test of the HV students on the FIN2 data (README "HV plan", "After it"). Claude Haiku 5.5, three seeds, 32 answers per call for both, trainer of WP2. hg = GeoOPD (ten questions), hv = the verdict student.
Rows, metric, draws of geo_fin2.py; interval = stricter of percentile and basic bootstrap (geo_ft.py). Read-outs: the best one of each student on the development rows (results/geo_hv_dev.json).
PASS: hg - hv has a 95% interval above 0. Reported next to it: hg - untrained, and the same pair with the old trainer (gw - v32), whose reads belong to FIN2.
python geo_hvt.py config (only if HV passed) | read arm= seed= | analyze (once, after the FIN2 analyses) | dry"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_ft as T  # noqa: E402
F, R0 = T.F, T.R0; CFG, RES, HV = R0 / "geo_hvt_config.json", R0 / "geo_hvt.json", R0 / "geo_hv_dev.json"; F.OWN.update(hg=F.W2, hv=["q0"]); OLD = ("gw", "v32")
def run(c, dev, fake=False, same=False):
    A, st, n, ok = F.prepare(c, dev, fake); one, D = st.ones(), st.draws(F.NB, np.random.default_rng(9700)); g, v = c["pair"]; R = {"rows used": {u: [int(k.sum()), len(k)] for u, k in ok.items()}, "score": {}, "each seed": {}, "minus": {}}; P = {}
    if same: A.update({("cl", v, s, u): A["cl", g, s, u] for s in c["seeds"] for u in n})
    for t, a, sd in F.keys(c):
        f = F.fits(A, st, t, a, sd, F.ros(a)[c["readout"][f"{t}_{a}"]], n); P[a] = F.mean(st, f, *one), F.mean(st, f, *D); R["score"][a] = {"read-out": c["readout"][f"{t}_{a}"], **{str(k): round(float(x[0]), 4) for k, x in P[a][0].items()}}; R["each seed"][a] = [round(float(st.ev(z, *one)["total"][0]), 4) for z in f]; print("HVT", a, R["score"][a], R["each seed"][a], flush=True)
    for x, y in dict.fromkeys([(g, v), (g, "own"), (v, "own"), OLD]):
        if x not in P or y not in P: continue
        R["minus"][f"{x} - {y}"] = q = {str(k): [round(float(P[x][0][k][0] - P[y][0][k][0]), 4)] + [round(float(z), 4) for z in T.both(float(P[x][0][k][0] - P[y][0][k][0]), P[x][1][k] - P[y][1][k])] for k in P[x][0]}; print("HVT", x, "-", y, q, flush=True)
    R["PASS"] = bool(R["minus"][f"{g} - {v}"]["total"][1] > 0); return R
if __name__ == "__main__":
    s_, kw = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:])
    if s_ == "config":
        assert not CFG.exists(); d = json.loads(HV.read_text()); assert d["PASS"], "HV did not pass: no test"; o = json.loads(F.CFG.read_text())["readout"]
        CFG.write_text(json.dumps({"teachers": {"cl": ["hg", "hv", *OLD]}, "pair": ["hg", "hv"], "seeds": [0, 1, 2], "readout": {"own_own": o["own_own"], **{f"cl_{a}": o[f"cl_{a}"] for a in OLD}, **{f"cl_{a}": d["score"][a]["read-out"] for a in ("hg", "hv")}}}, indent=1)); print("HVT CONFIG", CFG.read_text())
    elif s_ == "read": assert CFG.exists() and kw["arm"] in ("hg", "hv"); F.stage_read("cl", kw["arm"], int(kw["seed"]))
    elif s_ == "analyze":
        assert not RES.exists() and all(f.exists() for f in T.FIRST), "once, after the FIN2 analyses"; R = run(json.loads(CFG.read_text()), False); RES.write_text(json.dumps(R, indent=1)); print("HVT RESULT", "PASS" if R["PASS"] else "NOT PASSED", flush=True)
    elif s_ == "dry":
        c = {"teachers": {"cl": [*OLD]}, "pair": [*OLD], "seeds": [0, 1, 2], "readout": {"own_own": "own slots", "cl_gw": "own slots", "cl_v32": "only ck"}}
        if kw["m"] == "dev": R = run(c, True); d = json.loads((R0 / "geo_fin2_config.json").read_text()); print("HVT DRY published students, development rows, no decision")
        else:
            if kw["m"] == "same": c["readout"]["cl_v32"] = "W2"      # the read-out of gw, so both sides are the same numbers
            R = run(c, False, True, kw["m"] == "same"); assert not R["PASS"]; assert kw["m"] != "same" or all(x == [0, 0, 0] for x in R["minus"]["gw - v32"].values()); print("HVT DRY", kw["m"], "random reads on the test rows: no PASS")
    else: raise SystemExit("unknown stage")
