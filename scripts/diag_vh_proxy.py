# POST HOC proxy for VH-2 on existing gate data: within template, (geo-verdict | evidence seen) - (geo-verdict | not seen).
import sys; sys.path.insert(0, "/home/arya/geodistill/scripts")
import numpy as np, pandas as pd
from diag_ident import load
rng = np.random.default_rng(1)
for sp, pre in (("gd_ue","e2b"),("gd_uf","e2b"),("gd_nf","e3")):
    g, v, nb = load(pre, sp, "geo"), load(pre, sp, "verdict"), load(pre, sp, "nogate")
    print("==", sp)
    rows = []
    for t in sorted(set(g.template)):
        G, V, N = g[g.template==t], v[v.template==t], nb[nb.template==t]
        r = dict(t=t, n=len(G), nog=N.v.mean(), vis_nog=N.idf.mean(), vis_g=G.idf.mean(), vis_v=V.idf.mean())
        for lab, m in (("S", True), ("U", False)):
            a, b = G[G.idf==m], V[V.idf==m]
            r[f"g{lab}"], r[f"v{lab}"], r[f"n{lab}"] = (a.v.mean() if len(a) else np.nan), (b.v.mean() if len(b) else np.nan), min(len(a), len(b))
        rows.append(r)
    R = pd.DataFrame(rows); R["dS"] = R.gS - R.vS; R["dU"] = R.gU - R.vU; R["inter"] = R.dS - R.dU
    print(R.round(3).to_string(index=False))
    ok = R[(R.nS >= 20) & (R.nU >= 20)]
    print(f"  templates with >=20 seen and unseen in both arms: {len(ok)}; interaction <0 in {(ok.inter<0).sum()}; mean {ok.inter.mean():+.3f}; dS mean {ok.dS.mean():+.3f}")
