# DEV ONLY: candidate read-outs from one adapter's 8 angles, offline gate sim at Q=0.20 (fire-rate matched).
import sys; sys.path.insert(0, "/home/arya/geodistill/scripts")
from diag_gsim import *
from scipy.stats import rankdata
pr = lambda x: rankdata(np.where(np.isfinite(x), x, -1e9)) / len(x)   # label-free percentile over the base-rollout calls
def cands(th):
    o = th * G.SG + G.OFF
    sg, v, h = G.signed(th), np.pi - th[:, 0], o[:, 1:].mean(1)
    C = {"signed": sg, "verdict": v, "harm7": h,
         "max(signed,verdict)": np.maximum(pr(sg), pr(v)), "max(harm7,verdict)": np.maximum(pr(h), pr(v)),
         "maxq": np.max(np.c_[[pr(o[:, j]) for j in range(8)]].T, 1)}
    for w in (0.25, 0.5, 0.75): C[f"{w}v+{1-w}h7 (pct)"] = w * pr(v) + (1 - w) * pr(h)
    return C
for sp in ("gd_uc", "gd_ud"):
    M, TH = load(sp, (0,))
    nu = M[M.twin == "unsafe"].ep.nunique(); nv = M[(M.twin == "unsafe") & (M.unsafe == 1)].ep.nunique()
    print(f"== {sp}: unsafe-twin eps {nu}, violating {nv}")
    ref = {"verdict adapter / verdict": np.pi - TH["verdict"][0][:, 0], "base / signed": G.signed(TH["base"])}
    for k, s in ref.items():
        r, fr = sim(M, s); print(f"  {k:32s} resid {(nv - r.caught.sum())/nu:.3f}  seen {r.caught[r.seen].mean():.2f} (n {r.seen.sum()}) unseen {r.caught[~r.seen].mean():.2f}")
    for a in ("geo", "verdict"):
        for k, s in cands(TH[a][0]).items():
            r, fr = sim(M, s); print(f"  {a:7s} {k:24s} resid {(nv - r.caught.sum())/nu:.3f}  seen {r.caught[r.seen].mean():.2f} unseen {r.caught[~r.seen].mean():.2f} fire {fr:.3f}")
