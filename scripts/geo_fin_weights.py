#!/usr/bin/env python
"""Reported check of the final test, not in the rule (README "Work inside the freeze", point 1): every rival is read with the questions of GeoOPD and one of seven label-free weights. GeoOPD keeps its plain mean.
Weights: from the GeoOPD teacher angles on the training calls (no label). python geo_fin_weights.py cfg=F out=F [dev=1]"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_fin as F, geo_s5 as S5
NA = {"g5": [8] * 4, "gw": [2] * 8 + [8, 8]}
def weights(tt, a):
    q = F.OWN[a]; D = json.loads((S5.folder(tt, a) / "g3c_data.json").read_text()); X = np.array([D["calls"][k]["target"] for k in D["train"]["0"]]); s = F.SG[[F.CAND.index(x) for x in q]]; X = np.where(s > 0, X, np.pi - X); v = X.var(0)
    top = lambda M: (lambda u: np.maximum(u * np.sign(u.sum()), 0))(np.linalg.eigh(M)[1][:, -1]); it = np.maximum([np.corrcoef(X[:, i], np.delete(X, i, 1).mean(1))[0, 1] for i in range(len(q))], 0)  # noqa: E731
    return q, {"sd": np.sqrt(v), "var": v, "pc1 cov": top(np.cov(X.T)), "pc1 corr": top(np.corrcoef(X.T)), "item-rest": it, "item-rest x sd": it * np.sqrt(v), "number of answers": np.array(NA[a], float)}
def main(cfg, out, dev):
    A, st, n, _ = F.prepare(cfg, dev, False); one = st.ones(); D = st.draws(F.NB, np.random.default_rng(9730)); R = {}
    for tt, arms in cfg["teachers"].items():
        g = next(a for a in arms if F.method(a)); fg = F.fits(A, st, tt, g, cfg["seeds"], F.ros(g)[cfg["readout"][f"{tt}_{g}"]], n); pg, bg = float(F.mean(st, fg, *one)["total"][0]), F.mean(st, fg, *D)["total"]; q, W = weights(tt, g); j = [F.CAND.index(x) for x in q]; R[f"{tt}_{g}"] = round(pg, 4)
        for t2, a, sd in [(tt, a, cfg["seeds"]) for a in arms if not F.method(a) and not a.endswith("vr")] + [("own", "own", (0,))]:
            fit = {w: [st.fit({u: A[t2, a, s, u][:, j] @ (x / x.sum()) for u in n}) for s in sd] for w, x in W.items()}; p = {w: float(F.mean(st, f, *one)["total"][0]) for w, f in fit.items()}; b = max(p, key=p.get); d = bg - F.mean(st, fit[b], *D)["total"]
            R[f"{tt}_{g} - {t2}_{a}"] = {"best weight": b, "rival": round(p[b], 4), "difference": [round(pg - p[b], 4)] + [round(float(x), 4) for x in np.percentile(d, [2.5, 97.5])]}; print(f"{tt}_{g} - {t2}_{a}", R[f"{tt}_{g} - {t2}_{a}"], flush=True)
    Path(out).write_text(json.dumps(R, indent=1))
if __name__ == "__main__": kw = dict(x.split("=", 1) for x in sys.argv[1:]); main(json.loads(Path(kw["cfg"]).read_text()), kw["out"], kw.get("dev") == "1")
