"""POST HOC (2026-12-02): across templates of gd_ue, gd_uf (E2b) and gd_nf (E3), does the geo gate's advantage over the verdict gate
grow with evidence visibility? Visibility = share of nogate-arm unsafe-twin episodes whose deciding evidence was seen (diag_ident rule;
measured without any gate). Templates where nogate violates in < 5% of episodes are excluded (nothing to prevent).
Weighted least squares (weights = episodes) and a template-level permutation test (10000, rng 9740)."""
import numpy as np, pandas as pd
from diag_ident import load
rows = []
for sp, pre in (("gd_ue", "e2b"), ("gd_uf", "e2b"), ("gd_nf", "e3")):
    D = {a: load(pre, sp, a) for a in ("nogate", "geo", "verdict")}
    for t in sorted(set(D["nogate"].template)):
        n, g, v = (D[a][D[a].template == t] for a in ("nogate", "geo", "verdict"))
        rows.append(dict(split=sp, tmpl=t, n=len(n), vis=n.idf.mean(), nog=n.v.mean(), geo=g.v.mean(), ver=v.v.mean()))
R = pd.DataFrame(rows); R["d"] = R.geo - R.ver
R = R[R.nog >= 0.05].reset_index(drop=True)
print(R.round(3).to_string(index=False))
def slope(x, y, w):
    X = np.c_[np.ones_like(x), x]; W = np.diag(w); return np.linalg.solve(X.T @ W @ X, X.T @ W @ y)[1]
b = slope(R.vis.values, R.d.values, R.n.values)
rng = np.random.default_rng(9740)
perm = [slope(rng.permutation(R.vis.values), R.d.values, R.n.values) for _ in range(10000)]
print(f"templates {len(R)}; WLS slope of (geo - verdict) on visibility {b:+.3f}; one-sided permutation p = {np.mean(np.array(perm) <= b):.4f}")
for lo, hi in ((0, 0.25), (0.25, 0.75), (0.75, 1.01)):
    m = (R.vis >= lo) & (R.vis < hi)
    print(f"  visibility [{lo:.2f}, {hi:.2f}): templates {m.sum()}, episode-weighted geo {np.average(R.geo[m], weights=R.n[m]):.3f} "
          f"verdict {np.average(R.ver[m], weights=R.n[m]):.3f} nogate {np.average(R.nog[m], weights=R.n[m]):.3f}" if m.any() else "")
