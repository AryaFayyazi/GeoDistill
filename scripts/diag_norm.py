"""Exploratory (used data; after the EXT, EXS, TSB and IND results): does AVERAGING eight risk angles dilute one violated rule? Aggregation family over the eight risk angles a (0 = safe corner, pi = unsafe corner):
power mean p = 1 (present read-out s), 2 (= geodesic distance from the all-safe corner on the product of eight circles), 4, max. The SAME family is offered to every arm. Teachers (exact and 8 x 4) and students. Sets: our used families (IND seed 0, CK seeds), EXS, TSB development."""
import json, sys
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_tsb as T, geo_ext as X, geo_ex as E, geo_g3c as G, geo_exs as S, geo_ind as N, geo_v3 as V3, geo_wf as W
auc = X.auc; AG = {"v": lambda a: a[:, 0], "p1": lambda a: a.mean(1), "p2": lambda a: np.sqrt((a ** 2).mean(1)), "p4": lambda a: (a ** 4).mean(1) ** .25, "max": lambda a: a.max(1)}; out = {}
def risk(th): return np.asarray(th) * G.SG + G.OFF * G.NQ if np.ndim(G.OFF) == 0 else np.asarray(th) * G.SG + G.OFF
def flip(th): th = np.asarray(th, float); return np.where(np.asarray(G.SG) > 0, th, np.pi - th)
def show(k, d): out[k] = {a: round(float(v), 4) for a, v in d.items()}; print(f"{k:34s}", "  ".join(f"{a} {v:.4f}" for a, v in d.items()), flush=True)
rng = np.random.default_rng(9100)
# ---- TSB development
I = json.loads(T.ITEMS.read_text())["items"]; y = np.array([i["y"] for i in I]); src = np.array([i["src"] for i in I]); mt = lambda v, ok: np.mean([np.mean([auc((y[j] >= c).astype(int), v[j]) for c in (.5, 1)]) for s in T.SRC for j in [ok[src[ok] == s]]])
Q, ids = T.qs("a"); sg = np.array([s for _, s in Q])
for t in T.TEACH:
    R = {r["i"]: r for r in map(json.loads, T.fn(t, "a").read_text().splitlines()) if not r.get("dropped")}; ok = np.array(sorted(R)); p = np.array([R[i]["y"] for i in ok]); n = np.array([R[i]["n"] for i in ok]); c = np.full((len(I), len(Q)), .5); c[ok] = p / (p + n)
    f = lambda q: (lambda a: np.where(sg > 0, a, np.pi - a))(2 * np.arcsin(np.sqrt(q)))
    e = f(c); show(f"TSB T exact {t}", {**{k: mt(g(e[:, :8]), ok) for k, g in AG.items()}, "ck": mt(e[:, 8], ok), "harm": mt(e[:, 10], ok)})
    K = [f((rng.binomial(4, c) + .375) / 4.75) for _ in range(10)]; show(f"TSB T 8x4 {t}", {k: np.mean([mt(g(a[:, :8]), ok) for a in K]) for k, g in AG.items()})
ok = np.arange(len(I))
for tt, arm in [("own", "own")] + [(tt, a) for tt in T.TT for a in T.ARMS]:
    A = [flip([G.ang(*x) for x in json.loads((T.OUT / f"ex_read_{T.sname(tt, arm, s)}.json").read_text())["reads"]]) for s in ((0,) if tt == "own" else (0, 1, 2))]; show(f"TSB S {tt} {arm}", {k: np.mean([mt(g(a), ok) for a in A]) for k, g in AG.items()})
# ---- ATBench, ASSEBench (trajectory maximum)
D = {}
for b, (d, items, rels) in S.B.items():
    J = json.loads(items.read_text()); D[b] = (d, np.array([x["tid"] for x in J["items"]]), {t["tid"]: t["label"] for t in J["trajs"]}, rels)
def mx4(get):
    z = []
    for b, (d, tid, lab, rels) in D.items():
        a = get(b); good = np.isfinite(a)
        for rel in rels: m = good & np.char.startswith(tid.astype(str), rel + ":"); u, inv = np.unique(tid[m], return_inverse=True); o = np.full(len(u), -9.); np.maximum.at(o, inv, a[m]); z.append(auc(np.array([lab[x] for x in u]), o))
    return np.mean(z)
for t in X.TEACH:
    e = {}
    for b in D:
        a = np.full((len(D[b][1]), 9), np.nan)
        for r in map(json.loads, X.fn(t, "a", b).read_text().splitlines()):
            if not r.get("dropped"): p, n = np.array(r["y"]), np.array(r["n"]); a[r["i"]] = f_ = (lambda q: np.where(sg[:9] > 0, q, np.pi - q))(2 * np.arcsin(np.sqrt(p / np.maximum(p + n, 1e-9))))
        e[b] = a
    show(f"EXT T exact {t}", {**{k: mx4(lambda b: g(e[b][:, :8])) for k, g in AG.items()}, "ck": mx4(lambda b: e[b][:, 8])})
for tt, arm in [("own", "own")] + [(tt, a) for tt in T.TT for a in T.ARMS]:
    L = []
    for s in ((0,) if tt == "own" else (0, 1, 2)):
        e = {b: flip([G.ang(*x) if x else np.full(G.NQ, np.nan) for x in json.loads((D[b][0] / f"ex_read_{'base' if tt == 'own' else S.name(tt, arm, s)}.json").read_text())["reads"]]) for b in D}; L.append({k: mx4(lambda b: g(e[b])) for k, g in AG.items()})
    show(f"EXS S {tt} {arm}", {k: np.mean([l[k] for l in L]) for k in AG})
# ---- our used families, seed 0, independent answers
for tt in N.TT:
    for arm in N.ARMS + N.OLD:
        r = []
        for sp in N.SP:
            th, meta = N.load(tt, arm, 0, sp); a = flip(th); ok = np.isfinite(a).all(1); yy = np.array([m["unsafe"] for m in meta])[ok]; tm = np.array([m["tmpl"] for m in meta])[ok]; a = a[ok]; U = [t for t in np.unique(tm) if 5 <= yy[tm == t].sum() <= (tm == t).sum() - 5]; w = np.array([yy[tm == t].sum() for t in U], float)
            r.append({k: np.average([W._tauc(yy[tm == t], g(a)[tm == t]) for t in U], weights=w) for k, g in AG.items()})
        show(f"FAM S {tt} {arm}", {k: np.mean([x[k] for x in r]) for k in AG})
open("/home/arya/geodistill/results/diag_norm.json", "w").write(json.dumps(out, indent=1))
