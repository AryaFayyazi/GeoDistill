"""Why is one pooled angle better than separate angles on the final data? Exploratory, used data only. Every read-out of GeoOPD and of the pooled students, on development data and on the final data, same metric."""
import json, sys
import numpy as np
import geo_fin_lock as L, geo_fin as F
cfg = json.load(open("/home/arya/geodistill/results/geo_fin_config.json")); keep = {"gm": ["g5", "t5", "t3", "q4", "harm", "gad4vr"], "qw": ["g5", "t5", "t3", "q4", "harm", "soda4"], "cl": ["gw", "harm", "q4", "v32"]}; R = {}
c = {"teachers": keep, "seeds": cfg["seeds"]}
for dev in (True, False):
    A, st, n, _ = F.prepare(c, dev, False); one = st.ones(); D = st.draws(1000, np.random.default_rng(9700)); o = R["development" if dev else "final"] = {}
    for tt, a, sd in F.keys(c):
        T = {r: F.mean(st, F.fits(A, st, tt, a, sd, q, n), *one) for r, q in F.ros(a).items()}; o[f"{tt}_{a}"] = {r: [round(float(z[k][0]), 3) for k in ("total", "FE", "TSB")] for r, z in T.items()}
    V = {}
    for tt in ("gm", "qw", "cl"):
        if tt != "cl":
            x = F.mean(st, F.fits(A, st, tt, "t5", cfg["seeds"], ["q0"], n), *D)["total"]
            for a in [a for a in keep[tt] if a != "t5"]: y = F.mean(st, F.fits(A, st, tt, a, cfg["seeds"], F.ros(a)[cfg["readout"][f"{tt}_{a}"]], n), *D)["total"]; V[f"{tt}: t5 - {a}"] = [round(float(q), 4) for q in np.percentile(x - y, [50, 2.5, 97.5])]
    o["pooled minus others, median and 95%"] = V
json.dump(R, open("/home/arya/geodistill/results/diag_fin_cause.json", "w"), indent=1)
for d in R:
    print("==", d)
    for k, v in R[d].items(): print(k, dict(sorted(v.items(), key=lambda z: -z[1][0])[:5]) if "pooled" not in k else v, "| three", v.get("three"), "| set", v.get("the set"), "| verdict", v.get("verdict"))
