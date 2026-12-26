#!/usr/bin/env python
"""OPA lock (README "OPA lock"): does it matter that GeoOPD learns on the agent's OWN calls? Each agent is trained once on its own calls (g5; the students of S5C and AG2) and once on another agent's calls (g5x):
Qwen3-8B <- Llama, Llama <- Ministral, Ministral <- Qwen3-8B. Same teacher, questions, number of answers and calls, trainer, seeds; same evaluation calls (the agent's own).
Read-out: the mean over the four trained questions in both cells. Metric, strata and draws of geo_fin.py, the same random draws for every agent.
Primary: own minus other, mean over three agents, two teachers and three seeds. Own calls count as helpful only if the 95% interval is above 0.
python geo_opa_lock.py out=F [seeds=0,1,2] [test=1: random reads]"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_ag2 as A2, geo_fin as F
kw = dict(x.split("=", 1) for x in sys.argv[1:]); test = kw.get("test") == "1"; assert not Path(kw["out"]).exists(), "it runs once"
SD = tuple(int(x) for x in kw.get("seeds", "0,1,2").split(",")); T, KEY = ("gm", "qw"), ("total", "FE", "TSB"); F.OWN["g5x"] = F.SET
ci = lambda p, b: [round(float(z), 4) for z in (p, *np.percentile(b, [2.5, 97.5]))]
out, P, B, fam = {"seeds": list(SD), "test": test, "agents": {}}, {k: [] for k in KEY}, {k: [] for k in KEY}, []
for a in A2.AGENTS:
    A2.setup(a); A, st, n, ok = F.prepare({"teachers": {t: ["g5", "g5x"] for t in T}, "seeds": list(SD)}, True, test); one, D = st.ones(), st.draws(F.NB, np.random.default_rng(9700)); fam.append(json.dumps({s: len(f) for s, f in st.F.items()}))
    R = out["agents"][a] = {"other calls from": A2.OPA[a], "rows used": {u: [int(k.sum()), len(k)] for u, k in ok.items()}, "families": json.loads(fam[-1]), "own minus other": {}}; p, b = {k: [] for k in KEY}, {k: [] for k in KEY}
    for t in T:
        f = {x: F.fits(A, st, t, x, SD, F.ros(x)["own slots"], n) for x in ("g5", "g5x")}; m = {x: (F.mean(st, v, *one), F.mean(st, v, *D)) for x, v in f.items()}
        for k in KEY: p[k].append(m["g5"][0][k][0] - m["g5x"][0][k][0]); b[k].append(m["g5"][1][k] - m["g5x"][1][k])
        R["own minus other"][t] = {"own": round(float(m["g5"][0]["total"][0]), 4), "other": round(float(m["g5x"][0]["total"][0]), 4), **{k: ci(p[k][-1], b[k][-1]) for k in KEY}}
    R["own minus other"]["mean of the teachers"] = {k: ci(np.mean(p[k]), np.mean(b[k], 0)) for k in KEY}
    for k in KEY: P[k].append(np.mean(p[k])); B[k].append(np.mean(b[k], 0))
out["same family list"] = len(set(fam)) == 1; M = out["own minus other, mean of the agents"] = {k: ci(np.mean(P[k]), np.mean(B[k], 0)) for k in KEY}; out["PRIMARY: own calls help"] = M["total"][1] > 0
print(json.dumps(out, indent=1)); Path(kw["out"]).write_text(json.dumps(out, indent=1)); print("OPA LOCK ANALYSIS", "TEST" if test else "DONE", out["PRIMARY: own calls help"])
