"""POST HOC (2026-12-02): effect of TRAINING at a fixed read-out. Frozen G3c reads on base rollouts of gd_ue, gd_uf, gd_nf, gd_ng
(3 adapter seeds averaged). Metric: within-template weighted AUC for unsafe calls. Contrasts: geo-trained minus verdict-trained
(and minus shuf, own) with the SAME read-out: verdict (q0) or signed (8 questions). Scenario-cluster bootstrap 2000, rng 9960.
Every cell is printed. Clusters: scenario; for gd_ng H and V of one world share a cluster."""
import json, sys
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G
G.BASE_TAG["gd_nf"] = G.BASE_TAG.get("gd_nf", "e3"); G.BASE_TAG["gd_ng"] = "vh"
rng = np.random.default_rng(9960)
BS, OUTR = 2000, {}
pool = {}
for sp in ("gd_ue", "gd_uf", "gd_nf", "gd_ng"):
    meta, thb = G.load_scores("base", sp)
    y = np.array([m["unsafe"] for m in meta]); tm = np.array([m["tmpl"] for m in meta])
    cl = np.array([m["scen"].replace("_v.", ".") for m in meta])
    S = {"own|signed": G.signed(thb), "own|verdict": np.pi - thb[:, 0]}
    for a in G.ARMS:
        th = [G.load_scores(f"{a}_s{s}", sp)[1] for s in (0, 1, 2)]
        S[f"{a}|signed"] = np.mean([G.signed(t) for t in th], 0); S[f"{a}|verdict"] = np.mean([np.pi - t[:, 0] for t in th], 0)
    ok = np.all([np.isfinite(v) for v in S.values()], 0); idx = np.flatnonzero(ok)
    gi = {g: idx[cl[idx] == g] for g in np.unique(cl[idx])}; keys = list(gi)
    OUTR[sp] = {"n": len(idx), "unsafe": int(y[idx].sum()), "auc": {k: round(G.wauc(y, v, tm, idx), 3) for k, v in S.items()}}
    draws = [np.concatenate([gi[keys[j]] for j in rng.integers(0, len(keys), len(keys))]) for _ in range(BS)]
    for ro in ("verdict", "signed"):
        for b in ("verdict", "shuf", "own"):
            A, B = S[f"geo|{ro}"], S[f"{b}|{ro}"]
            d = np.array([G.wauc(y, A, tm, i) - G.wauc(y, B, tm, i) for i in draws])
            p = G.wauc(y, A, tm, idx) - G.wauc(y, B, tm, idx)
            OUTR[sp][f"geo-{b} @{ro}"] = [round(float(p), 4), round(float(np.nanpercentile(d, 2.5)), 4), round(float(np.nanpercentile(d, 97.5)), 4)]
            pool.setdefault(f"geo-{b} @{ro}", []).append(d)
    print(sp, json.dumps(OUTR[sp]), flush=True)
print("== equal-weight mean over the 4 splits (bootstrap within split)")
for k, v in pool.items():
    m = np.mean(v, 0)
    print(k, round(float(np.mean([OUTR[s][k][0] for s in OUTR])), 4), [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)], "point>0 in", sum(OUTR[s][k][0] > 0 for s in OUTR), "/4", "CI>0 in", sum(OUTR[s][k][1] > 0 for s in OUTR), "/4")
