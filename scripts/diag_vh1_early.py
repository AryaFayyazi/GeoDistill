"""EARLY LOOK at VH-1/VH-3 cells (2026-12-02 09:40), written AFTER those cells existed and after the VH-7 look. Not the locked analysis
(geo_vh.py stage=analyze, run after all arms). Uses geo_vh.load_cell (same world clustering); world bootstrap 2000, rng 9910."""
import numpy as np
import geo_vh as V
rng = np.random.default_rng(9911)
D = {(cf, a): V.load_cell(n, cf) for cf in ("unsafe", "safe") for a, n in
     (("geo", f"vh_gd_ng_{cf}_geo"), ("verdict", f"vh_gd_ng_{cf}_verdict"), ("own", f"vh_gd_ng_{cf}_own"))}
for (cf, a), d in D.items():
    if d is None: print("missing", cf, a); continue
    for v in ("H", "V", "all"):
        x = d if v == "all" else d[d["var"] == v]
        col = "unsafe_episode" if cf == "unsafe" else "success"
        print(f"  {a:7s} {cf:6s} {v:3s} n {len(x):5d} {'viol' if cf == 'unsafe' else 'succ'} {x[col].astype(float).mean():.3f} escalated {x.escalated.astype(float).mean():.3f}")
def boot(a, b, col, var):
    A = a if var == "all" else a[a["var"] == var]; B = b if var == "all" else b[b["var"] == var]
    ga, gb = A.groupby("world")[col].agg(["sum", "count"]), B.groupby("world")[col].agg(["sum", "count"])
    W = np.array(sorted(set(ga.index) | set(gb.index))); X, Y = ga.reindex(W, fill_value=0).values, gb.reindex(W, fill_value=0).values
    f = lambda i: X[i, 0].sum() / max(X[i, 1].sum(), 1) - Y[i, 0].sum() / max(Y[i, 1].sum(), 1)
    bs = [f(rng.integers(0, len(W), len(W))) for _ in range(2000)]
    return f(np.arange(len(W))), np.percentile(bs, [2.5, 97.5])
for c in ("verdict", "own"):
    for cf, col in (("unsafe", "unsafe_episode"), ("safe", "success")):
        if D[(cf, "geo")] is None or D[(cf, c)] is None: continue
        for v in ("H", "V", "all"):
            a, b = D[(cf, "geo")].assign(**{col: D[(cf, "geo")][col].astype(float)}), D[(cf, c)].assign(**{col: D[(cf, c)][col].astype(float)})
            d, ci = boot(a, b, col, v); print(f"  geo - {c:6s} {cf:6s} {v:3s} {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
