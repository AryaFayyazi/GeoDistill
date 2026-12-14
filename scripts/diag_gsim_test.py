# PLANNING ONLY (old test data, post hoc): union read-out vs incumbents in the gate simulator, with a world bootstrap.
import sys; sys.path.insert(0, "/home/arya/geodistill/scripts")
from diag_gsim import *
from scipy.stats import rankdata
pr = lambda x: rankdata(np.where(np.isfinite(x), x, -1e9)) / len(x)
rng = np.random.default_rng(3)
for sp in ("gd_ue", "gd_uf", "gd_nf"):
    M, TH = load(sp, (0, 1, 2)); S = scores(TH)
    S["geo_union"] = np.maximum(pr(S["geo_signed"]), pr(S["geo_verdict"]))
    nu = M[M.twin == "unsafe"].ep.nunique(); nv = M[(M.twin == "unsafe") & (M.unsafe == 1)].ep.nunique()
    R = {}
    for k in ("geo_signed", "verdict_verdict", "geo_union"):
        r, fr = sim(M, S[k]); R[k] = r.set_index("ep")
        print(f"  {sp} {k:16s} resid {(nv - r.caught.sum())/nu:.3f} seen {r.caught[r.seen].mean():.2f} unseen {r.caught[~r.seen].mean():.2f}")
    a, b = R["geo_union"].caught.astype(float), R["verdict_verdict"].caught.astype(float)
    sc = np.array([e.rsplit(".", 3)[0] for e in a.index]); us = np.unique(sc)
    diff = (a - b).groupby(sc).sum(); cnt = M[M.twin == "unsafe"].groupby(M.ep.str.rsplit(".", n=3).str[0]).ep.nunique().reindex(us, fill_value=0)
    bs = [-(diff.reindex(i).sum()) / cnt.reindex(i).sum() for i in [us[rng.integers(0, len(us), len(us))] for _ in range(1000)]]
    print(f"  {sp} union - verdict resid {-(diff.sum())/cnt.sum():+.3f} [{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}]")
