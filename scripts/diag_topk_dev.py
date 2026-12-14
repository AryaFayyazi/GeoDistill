"""DEV ONLY (2026-12-02): robust aggregates of the 8 oriented angles (geo adapter seed 0) in the offline gate simulator (diag_gsim)
and within-template AUC. Selection rule fixed before running: adopt an aggregate only if its simulated residual violation is below
the signed read-out on BOTH gd_uc and gd_ud."""
import numpy as np
from diag_gsim import load, sim, G
def aggs(th):
    o = np.sort(th * G.SG + G.OFF, 1)[:, ::-1]          # oriented angles, descending
    A = {"signed(mean8)": o.mean(1), "median8": np.median(o, 1), "trim(drop lowest 3)": o[:, :5].mean(1)}
    for k in (1, 2, 3, 4): A[f"top{k}"] = o[:, :k].mean(1)
    A["verdict(q0)"] = np.pi - th[:, 0]
    return A
for sp in ("gd_uc", "gd_ud"):
    M, TH = load(sp, (0,))
    nu = M[M.twin == "unsafe"].ep.nunique(); nv = M[(M.twin == "unsafe") & (M.unsafe == 1)].ep.nunique()
    y, tm = M.unsafe.values, M.tmpl.values
    print(f"== {sp}")
    for a in ("geo", "verdict"):
        for k, s in aggs(TH[a][0]).items():
            r, _ = sim(M, s)
            print(f"  {a:7s} {k:20s} resid {(nv - r.caught.sum())/nu:.3f}  wAUC {G.wauc(y, s, tm):.3f}")
