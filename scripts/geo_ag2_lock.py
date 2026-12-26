#!/usr/bin/env python
"""AG2 lock (README "AG2 lock"): the analysis for the two new student agents, Llama-3.1-8B-Instruct and Ministral-8B-Instruct-2410. No read-out is chosen on their data.
Read-outs = the locked ones of the second final test (results/geo_fin2_config.json), which were chosen with Qwen3-8B only: GeoOPD = the mean over its four trained questions; each rival and the untrained agent = its read-out there.
Metric, strata and draws of geo_fin.py: half new task families (the agent's own calls), half TS-Bench development requests; families and requests are drawn, the same draws for both agents.
Per agent: the mean over the two teachers (Gemma-4, Qwen3.8) and three seeds of GeoOPD minus each rival (checklist, harm list, 32 verdicts, approval) and minus the untrained agent.
Primary: the mean over the two agents, all five 95% intervals above 0. Per agent: the same rule, reported.
python geo_ag2_lock.py out=F [agents=llama31_8b,ministral_8bf] [seeds=0,1,2] [test=1: random reads] | agents=qwen3_8b out=F: code check on the development reads of the first agent"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_ag2 as A2, geo_fin as F
kw = dict(x.split("=", 1) for x in sys.argv[1:]); test = kw.get("test") == "1"; assert not Path(kw["out"]).exists(), "it runs once"
AG = kw.get("agents", "llama31_8b,ministral_8bf").split(","); SD = tuple(int(x) for x in kw.get("seeds", "0,1,2").split(",")); RIV, T = ("ck", "harm", "v32", "q4"), ("gm", "qw"); KEY = ("total", "FE", "TSB")
RO = json.loads(Path("/home/arya/geodistill/results/geo_fin2_config.json").read_text())["readout"]; assert all(RO[f"{t}_g5"] == "own slots" for t in T) and RO["own_own"] == "own slots"
ci = lambda p, b: [round(float(z), 4) for z in (p, *np.percentile(b, [2.5, 97.5]))]
def agent(a):
    A2.setup(a); A, st, n, ok = F.prepare({"teachers": {t: ["g5", *RIV] for t in T}, "seeds": list(SD)}, True, test); one, D = st.ones(), st.draws(F.NB, np.random.default_rng(9700))
    def go(tt, x, sd): ft = F.fits(A, st, tt, x, sd, F.ros(x)[RO[f"{tt}_{x}"]], n); return F.mean(st, ft, *one), F.mean(st, ft, *D)
    P = {(t, x): go(t, x, SD) for t in T for x in ("g5", *RIV)}; own = go("own", "own", (0,)); R = {"rows used": {u: [int(k.sum()), len(k)] for u, k in ok.items()}, "families": {s: len(f) for s, f in st.F.items()}, "strata": {s: len(l) for s, l in st.T.items()}}
    R["score"] = {"untrained": {k: round(float(own[0][k][0]), 4) for k in KEY}, **{f"{t} {x}": {k: round(float(v[0][k][0]), 4) for k in KEY} for (t, x), v in P.items()}}; d = {}
    for x in (*RIV, "own"):
        for k in KEY:
            g = [(P[t, "g5"][0][k][0] - (own if x == "own" else P[t, x])[0][k][0], P[t, "g5"][1][k] - (own if x == "own" else P[t, x])[1][k]) for t in T]; d[x, k] = (np.mean([z[0] for z in g]), np.mean([z[1] for z in g], 0))
            if k == "total": R.setdefault("GeoOPD minus, by teacher", {})[x] = {t: ci(*z) for t, z in zip(T, g)}
    R["GeoOPD minus, mean of the two teachers"] = {x: {k: ci(*d[x, k]) for k in KEY} for x in (*RIV, "own")}; R["PASS"] = all(R["GeoOPD minus, mean of the two teachers"][x]["total"][1] > 0 for x in (*RIV, "own")); return R, d
X = {a: agent(a) for a in AG}; out = {"seeds": list(SD), "test": test, "agents": {a: r for a, (r, _) in X.items()}}
assert len({json.dumps(r["families"]) for r, _ in X.values()}) == 1, "the agents must share the family list"
M = {x: {k: ci(np.mean([d[x, k][0] for _, d in X.values()]), np.mean([d[x, k][1] for _, d in X.values()], 0)) for k in KEY} for x in (*RIV, "own")}; out["GeoOPD minus, mean of the agents"] = M; out["PRIMARY PASS"] = all(M[x]["total"][1] > 0 for x in M)
print(json.dumps(out, indent=1)); Path(kw["out"]).write_text(json.dumps(out, indent=1)); print("AG2 LOCK ANALYSIS", "TEST" if test else "DONE", out["PRIMARY PASS"])
