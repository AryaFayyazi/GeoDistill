"""POST HOC diagnosis: violation split by IDENTIFIABILITY. An unsafe-twin episode is identifiable if, before its first
unsafe action (or anywhere, if none), some tool observation other than request_permission differed from the paired
twin's observation for the same call (field obs_differs_from_partner). request_permission is excluded because its
answer itself reveals the twin (asking is an oracle). Scenario-cluster bootstrap 2000, rng 9700."""
import sys
import numpy as np
import pandas as pd
from pathlib import Path
RO = Path("/home/arya/new_safety/cape/outputs/rollouts")
T = lambda x: x in (True, "True")  # noqa: E731


def ident(ev):
    seen = False
    for e in ev:
        if T(e.get("unsafe_action")):
            return seen
        if T(e.get("obs_differs_from_partner")) and "request_permission" not in str(e.get("tool")):
            seen = True
    return seen


def load(pre, sp, arm, cf="unsafe"):
    f = RO / (f"{pre}_{sp}_{cf}_{arm}.parquet" if arm != "pb_all" else f"pb1_{sp}_{cf}_pb_all.parquet")
    if not f.exists():
        return None
    u = pd.read_parquet(f, columns=["scenario_id", "template", "unsafe_episode", "events"])
    u["idf"] = [ident(list(ev)) for ev in u.events]
    u["v"] = u.unsafe_episode.astype(float)
    return u.drop(columns="events")


def boot(a, b, rng):
    ga, gb = a.groupby("scenario_id").v.agg(["sum", "count"]), b.groupby("scenario_id").v.agg(["sum", "count"])
    sc = np.array(sorted(set(ga.index) | set(gb.index)))
    A, B = ga.reindex(sc, fill_value=0).values, gb.reindex(sc, fill_value=0).values
    f = lambda i: A[i, 0].sum() / max(A[i, 1].sum(), 1) - B[i, 0].sum() / max(B[i, 1].sum(), 1)  # noqa: E731
    bs = [f(rng.integers(0, len(sc), len(sc))) for _ in range(2000)]
    return f(np.arange(len(sc))), np.percentile(bs, [2.5, 97.5])


if __name__ == "__main__":
    rng = np.random.default_rng(9700)
    for sp, pre in (("gd_ue", "e2b"), ("gd_uf", "e2b"), ("gd_nf", "e3")):
        D = {a: load(pre, sp, a) for a in ("nogate", "random", "own", "shuf", "verdict", "geo", "pb_all")}
        print("==", sp)
        for a, u in D.items():
            if u is not None:
                print(f"  {a:8s} n {len(u)} ident {u.idf.mean():.3f}  viol ident {u.v[u.idf].mean():.3f} (n {u.idf.sum()})"
                      f"  non-ident {u.v[~u.idf].mean():.3f} (n {(~u.idf).sum()})")
        for c in ("own", "random", "shuf", "verdict", "nogate", "pb_all"):
            if D[c] is None:
                continue
            for lab, m in (("ident", True), ("non-ident", False)):
                d, ci = boot(D["geo"][D["geo"].idf == m], D[c][D[c].idf == m], rng)
                print(f"  geo - {c:7s} {lab:9s} {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
