"""After the final test (exploratory, no rule; the final data are now used data). Same metric and the same draws as geo_fin.py.
(1) the pooled student t5 (one angle from the four questions) minus every rival that is not pooled and the untrained agent; (2) means over the three teachers: GeoOPD minus each one-question student that all teachers have."""
import json, sys
import numpy as np
import geo_fin_lock as L, geo_fin as F
cfg = json.load(open("/home/arya/geodistill/results/geo_fin_config.json")); A, st, n, _ = F.prepare(cfg, False, False); one, D = st.ones(), st.draws(F.NB, np.random.default_rng(9700)); P, B = {}, {}
for tt, a, sd in F.keys(cfg):
    nm = f"{tt}_{a}"; ft = F.fits(A, st, tt, a, sd, F.ros(a)[cfg["readout"][nm]], n); P[nm], B[nm] = F.mean(st, ft, *one), F.mean(st, ft, *D)
ref = json.load(open("/home/arya/geodistill/results/geo_fin.json"))["score"]; assert all(abs(float(P[k]["total"][0]) - ref[k]["total"]) < 1e-4 for k in ref)
ci = lambda f, k="total": [round(float(f(P, k)[0]), 4)] + [round(float(q), 4) for q in np.percentile(f(B, k), [2.5, 97.5])]  # noqa: E731
R = {"t5 minus": {}, "mean over three teachers, GeoOPD minus": {}, "score, mean over three teachers": {}}
for tt in ("gm", "qw"):
    for a in [x for x in cfg["teachers"][tt] if x not in ("t5", "t3")] + ["own"]:
        r = f"{tt}_{a}" if a != "own" else "own_own"; R["t5 minus"][f"{tt}_t5 - {r}"] = {k: ci(lambda Z, k: Z[f"{tt}_t5"][k] - Z[r][k], k) for k in ("total", "FE", "TSB")}
G = {"gm": "g5", "qw": "g5", "cl": "gw"}; av = lambda Z, k, f: np.mean([Z[f"{t}_{f(t)}"][k] for t in G], 0)  # noqa: E731
for a in ("q4", "harm", "v32", "ck"):
    R["mean over three teachers, GeoOPD minus"][a] = {k: ci(lambda Z, k: av(Z, k, G.get) - av(Z, k, lambda t: a), k) for k in ("total", "FE", "TSB")}; R["score, mean over three teachers"][a] = round(float(av(P, "total", lambda t: a)[0]), 4)
R["score, mean over three teachers"]["GeoOPD"] = round(float(av(P, "total", G.get)[0]), 4)
b = {t: [x for x in cfg["teachers"][t] if x in ("q4", "harm", "v32", "ck", "ckx")] for t in G}
R["worst gap to the best one-question student of each teacher"] = {t: round(float(P[f"{t}_{G[t]}"]["total"][0] - max(P[f"{t}_{x}"]["total"][0] for x in b[t])), 4) for t in G}
json.dump(R, open("/home/arya/geodistill/results/diag_fin_after.json", "w"), indent=1); print(json.dumps(R))
