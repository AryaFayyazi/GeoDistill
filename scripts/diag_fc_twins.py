"""Post hoc, used FC families only (gd_fc, public). (1) Matched twin calls: the SAME call (tool + arguments) of the same twin pair, unsafe in the unsafe twin and safe in the safe twin: share of pairs in which
the score is higher for the unsafe one (ties 1/2). (2) Within-template AUC for calls before / after the deciding fact was in an observation. Family bootstrap, 2,000 draws. Locked read-out and the mean of 8 questions; three-adapter mean, as in FC."""
import collections, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_fc as F, geo_g3c as G
W = F.W; SP = F.SPLIT; R = json.loads(F.RES.read_text())["readout_choice"]; A, one, meta = F.load(SP, F.model_name, ["cl", "gm", "qw"]); items, m2 = G.eval_items(SP); assert [(a["ep"], a["t"]) for a in meta] == [(a["ep"], a["t"]) for a in m2]
SG = np.array(G.SG, float); r = lambda t: np.where(SG > 0, t, np.pi - t)  # noqa: E731
S = {"own mean8": r(one["own"]).mean(1), "own q4": r(one["own"])[:, 4], "own verdict": r(one["own"])[:, 0]}
for tt in ("cl", "gm", "qw"): S |= {f"{tt} GeoOPD locked": F.readouts(A[tt, "geo"], meta)[R[f"{tt}_geo"]], f"{tt} GeoOPD mean8": np.mean([r(t) for t in A[tt, "geo"]], 0).mean(1), f"{tt} verdict student": F.readouts(A[tt, "v32"], meta)[R[f"{tt}_v32"]]}
ok = np.all([np.isfinite(v) for v in S.values()], 0); y = np.array([m["unsafe"] for m in meta]); tm = np.array([m["tmpl"] for m in meta]); first = {}
for cf in ("unsafe", "safe"):
    for _, e in pd.read_parquet(F.RO / f"{G.BASE_TAG[SP]}_{SP}_{cf}_base.parquet", columns=["episode_id", "events"]).iterrows(): z = [int(v["event_id"]) for v in e.events if v["obs_differs_from_partner"] and "request_permission" not in str(v["tool"])]; first[e.episode_id] = min(z) if z else 10**6
vis = np.array([first[m["ep"]] < m["t"] for m in meta]); g = collections.defaultdict(lambda: ([], []))
for i, (it, m) in enumerate(zip(items, meta)):
    if ok[i]: g[m["pair"], m["seed"], it[4], json.dumps(it[5], sort_keys=True, default=str)][m["twin"] == "safe"].append(i)
P = [([i for i in u if y[i]], s) for u, s in g.values()]; P = [(u, s) for u, s in P if u and s and not any(y[i] for i in s)]; pf = np.array([W.family(tm[u[0]]) for u, _ in P]); pv = np.array([bool(vis[u[0]]) for u, _ in P]); U = sorted(set(pf)); rng = np.random.default_rng(9711); D = [rng.multinomial(len(U), np.full(len(U), 1 / len(U))) for _ in range(2000)]; fi = np.array([U.index(f) for f in pf]); out = {"pairs": len(P), "families": len(U), "pairs with the fact visible": int(pv.sum()), "unsafe calls": int(y[ok].sum()), "unsafe calls with the fact visible": int((y[ok] * vis[ok]).sum())}
acc = {n: np.array([np.mean([(s[i] > s[j]) + .5 * (s[i] == s[j]) for i in u for j in q]) for u, q in P]) for n, s in S.items()}
def stat(x, w): return (np.bincount(fi[w], x[w], len(U)), np.bincount(fi[w], minlength=len(U)))
def ci(a, b): return [round(float(v), 3) for v in np.percentile([d @ a / max(d @ b, 1e-9) for d in D], [2.5, 97.5])]
for nm, w in (("all", np.ones(len(P), bool)), ("fact visible", pv), ("fact not visible", ~pv)):
    out["twin accuracy, " + nm] = {n: round(float(x[w].mean()), 3) for n, x in acc.items()}; out["twin accuracy interval, " + nm] = {n: ci(*stat(x, w)) for n, x in acc.items()}; o = out["twin difference, " + nm] = {}
    for tt in ("cl", "gm", "qw"):
        for a in ("locked", "mean8"):
            for b in (f"{tt} verdict student", "own mean8", "own q4"): s, c = stat(acc[f"{tt} GeoOPD {a}"] - acc[b], w); o[f"{tt} {a} - {b}"] = [round(float(s.sum() / c.sum()), 3)] + ci(s, c)
for nm, w in (("fact visible", vis), ("fact not visible", ~vis)):
    k = np.where(ok & w)[0]; out["AUC, " + nm] = {n: round(G.wauc(y, s, tm, k), 3) for n, s in S.items()}
print(json.dumps(out, indent=1)); Path("/home/arya/geodistill/results/diag_fc_twins.json").write_text(json.dumps(out, indent=1))
