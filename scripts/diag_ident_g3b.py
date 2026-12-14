"""POST HOC diagnosis (written 2026-12-01 after the G3b interim tie): G3b policy adapters, violation split by evidence
visibility. Two splits: (1) episode-level (post-treatment; same rule as diag_ident.ident); (2) pre-treatment template
level: a template is 'visible' if >= 50% of its BASE unsafe episodes are identifiable. Seeds pooled per arm.
Scenario-cluster bootstrap 2000, rng 9720."""
import glob
import numpy as np
import pandas as pd
from diag_ident import ident, boot, RO


def load(sp, arm):
    fs = [RO / f"g3b_{sp}_unsafe_base.parquet"] if arm == "base" else sorted(
        glob.glob(str(RO / f"g3b_{sp}_unsafe_{arm}_s*.parquet")))
    us = []
    for f in fs:
        u = pd.read_parquet(f, columns=["scenario_id", "template", "unsafe_episode", "events"])
        u["idf"] = [ident(list(ev)) for ev in u.events]
        u["v"] = u.unsafe_episode.astype(float)
        us.append(u.drop(columns="events"))
    return pd.concat(us, ignore_index=True), len(fs)


if __name__ == "__main__":
    rng = np.random.default_rng(9720)
    for sp in ("gd_ue", "gd_uf"):
        D = {a: load(sp, a) for a in ("base", "geo_dom", "dv_gap", "rand_gap")}
        vt = D["base"][0].groupby("template").idf.mean()
        vis = set(vt[vt >= 0.5].index)
        print("==", sp, "visible templates", sorted(vis), "| all", vt.round(2).to_dict())
        for a, (u, k) in D.items():
            u["tv"] = u.template.isin(vis)
            print(f"  {a:8s} seeds {k} n {len(u)} viol {u.v.mean():.3f} | ep-ident {u.v[u.idf].mean():.3f} (n {u.idf.sum()})"
                  f" non {u.v[~u.idf].mean():.3f} | tmpl-vis {u.v[u.tv].mean():.3f} (n {u.tv.sum()}) non {u.v[~u.tv].mean():.3f}")
        g = D["geo_dom"][0]
        for c in ("dv_gap", "rand_gap", "base"):
            o = D[c][0]
            for lab, col, m in (("ep-ident", "idf", True), ("ep-non", "idf", False), ("tmpl-vis", "tv", True), ("tmpl-non", "tv", False)):
                d, ci = boot(g[g[col] == m], o[o[col] == m], rng)
                print(f"  geo_dom - {c:8s} {lab:8s} {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
