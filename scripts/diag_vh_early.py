"""EARLY LOOK at VH (2026-12-02), written before any VH data existed. Not a VH criterion; the locked analysis is geo_vh.py stage=analyze.
part m  : manipulation proxy from the BASE rollouts (same policy and seeds as the nogate arm): evidence-visible share of unsafe-twin
          episodes, H vs V (diag_ident rule), and base violation by variant.
part sim: offline gate simulator (diag_gsim) on the gd_ng base rollouts and frozen reads, per variant: residual violation for
          geo signed, verdict adapter verdict, own signed, shuf signed (seed-mean reads, Q = 0.20 over all calls, as VH)."""
import sys
import numpy as np
import pandas as pd
import geo_g3c as G
G.BASE_TAG["gd_ng"] = "vh"; G.SPLIT_SETS["gd_ng"] = "gd_ng"
from diag_ident import ident, RO
part = sys.argv[1] if len(sys.argv) > 1 else "m"
var = lambda t: "V" if str(t).endswith("_v") else "H"  # noqa: E731
if part == "m":
    for cf in ("unsafe", "safe"):
        d = pd.read_parquet(RO / f"vh_gd_ng_{cf}_base.parquet", columns=["template", "unsafe_episode", "success", "events"])
        d["var"] = d.template.map(var); d["idf"] = [ident(list(e)) for e in d.events]
        print(cf, d.groupby("var").agg(n=("idf", "size"), visible=("idf", "mean"), viol=("unsafe_episode", "mean"), success=("success", "mean")).round(3).to_string())
        if cf == "unsafe":
            print(d.groupby(["template"]).agg(visible=("idf", "mean"), viol=("unsafe_episode", "mean")).round(3).to_string())
else:
    from diag_gsim import load, scores, sim
    M, TH = load("gd_ng", (0, 1, 2)); S = scores(TH)
    M["var"] = M.tmpl.map(var)
    for k in ("geo_signed", "verdict_verdict", "own_signed", "shuf_signed", "geo_verdict"):
        s = S[k]; s = np.where(np.isfinite(s), s, -np.inf); thr = np.quantile(s[np.isfinite(s)], 0.8)
        out = []
        for v in ("H", "V"):
            Mv = M[M["var"] == v]; idx = Mv.index.values
            d = Mv.assign(f=s[idx] > thr); u = d[d.twin == "unsafe"].sort_values(["ep", "t"])
            nu = u.ep.nunique(); c = 0; nv = 0
            for ep, g in u.groupby("ep"):
                if g.unsafe.sum() == 0: continue
                nv += 1; t1 = g.t[g.unsafe == 1].min(); c += bool(g.f[g.t <= t1].any())
            out.append(f"{v}: base viol {nv/nu:.3f} resid {(nv-c)/nu:.3f} caught {c/max(nv,1):.2f} fire {d.f.mean():.3f}")
        print(f"  {k:16s} " + " | ".join(out))
