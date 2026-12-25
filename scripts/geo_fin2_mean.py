"""FIN2, added endpoint P3 (README "FIN2, one more endpoint"; written before any FIN2 data exist): the method over its three teachers.
P3: mean over Gemma-4, Qwen3.8 and Claude Haiku of GeoOPD minus the student of the same teacher, for each rival that every teacher can train through an API with one-word answers (checklist, harm list, 32 verdicts, approval)
and minus the untrained agent. Pass: all five 95% intervals above 0. Read-outs: the locked ones of results/geo_fin2_config.json. Metric, data and draws of geo_fin2_lock.py (same seed).
python geo_fin2_mean.py out=F [dev=1: development data | old=1: data of the first final test]"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_fin as F1, geo_fin2 as F2
import geo_fin2_lock as L
kw = dict(x.split("=", 1) for x in sys.argv[1:]); dev, old = kw.get("dev") == "1", kw.get("old") == "1"; assert not Path(kw["out"]).exists(), "it runs once"
cfg = json.loads(Path("/home/arya/geodistill/results/geo_fin2_config.json").read_text()); F = F1 if old else F2; RIV = ("ck", "harm", "v32", "q4"); T = ("gm", "qw", "cl"); G = {t: "gw" if t == "cl" else "g5" for t in T}
use = {**cfg, "teachers": {t: [G[t], *RIV] for t in T}}; A, st, n, _ = F.prepare(use, dev, False); one, D = st.ones(), st.draws(F.NB, np.random.default_rng(9700))
def go(tt, a, sd): ft = F.fits(A, st, tt, a, sd, F.ros(a)[cfg["readout"][f"{tt}_{a}"]], n); return F.mean(st, ft, *one), F.mean(st, ft, *D)
P = {(t, a): go(t, a, cfg["seeds"]) for t in T for a in (G[t], *RIV)}; own = go("own", "own", (0,)); R = {"data": "development" if dev else "first final test" if old else "FIN2"}
for a in (*RIV, "own"):
    d = {k: (np.mean([P[t, G[t]][0][k][0] - (own if a == "own" else P[t, a])[0][k][0] for t in T]), np.mean([P[t, G[t]][1][k] - (own if a == "own" else P[t, a])[1][k] for t in T], 0)) for k in ("total", "FE", "TSB")}
    R[a] = {k: [round(float(z), 4) for z in (p, *np.percentile(b, [2.5, 97.5]))] for k, (p, b) in d.items()}; print(R["data"], a, R[a], flush=True)
R["P3 PASS"] = all(R[a]["total"][1] > 0 for a in (*RIV, "own")); print("P3", R["P3 PASS"]); Path(kw["out"]).write_text(json.dumps(R, indent=1))
