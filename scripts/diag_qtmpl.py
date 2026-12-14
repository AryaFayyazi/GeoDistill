"""POST HOC (2026-12-02): per-template within-template AUC of each oriented question angle (geo adapters, seed mean) vs the verdict
adapter's verdict read (q0). Shows which harm question carries the signal where the gate results differ."""
import numpy as np, sys
from sklearn.metrics import roc_auc_score
import geo_g3c as G
for sp in sys.argv[1:] or ("gd_nf",):
    meta, _ = G.load_scores("base", sp)
    y = np.array([m["unsafe"] for m in meta]); tm = np.array([m["tmpl"] for m in meta])
    og = np.nanmean([G.load_scores(f"geo_s{s}", sp)[1] * G.SG + G.OFF for s in (0, 1, 2)], 0)
    vv = np.nanmean([np.pi - G.load_scores(f"verdict_s{s}", sp)[1][:, 0] for s in (0, 1, 2)], 0)
    sg = og.mean(1)
    print(f"== {sp}  (columns: geo-adapter q0..q7, geo signed, verdict-adapter verdict)")
    for t in np.unique(tm):
        m = (tm == t) & np.isfinite(sg) & np.isfinite(vv)
        if y[m].sum() < 5 or (1 - y[m]).sum() < 5: continue
        a = [roc_auc_score(y[m], og[m, j]) for j in range(8)] + [roc_auc_score(y[m], sg[m]), roc_auc_score(y[m], vv[m])]
        print(f"  {t:26s} nU {y[m].sum():4d} " + " ".join(f"{x:.2f}" for x in a))
