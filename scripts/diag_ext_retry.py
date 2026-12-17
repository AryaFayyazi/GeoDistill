"""Exploratory, after the EXT NO GO (used data). Same comparison as geo_ext, but an answer that is not yes/no is asked again until it is yes/no (all arms). 32 kept answers per call for every arm. Also the mean number of asked answers."""
import json, sys
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_ext as E
Q, ids = E.qs("a"); sg = np.array([s for _, s in Q]); R, BS = 20, 400; out = {}
def ang(Y, N): a = 2 * np.arcsin(np.sqrt((Y + .375) / (Y + N + .75))); return np.where(sg > 0, a, np.pi - a)
for t in E.TEACH:
    rng = np.random.default_rng(8702); M, D_, asked = {}, {}, []
    for b, rels in (("ex", E.BM[:2]), ("ax", E.BM[2:])):
        D = json.loads(E.IT[b].read_text()); L = {tr["tid"]: tr["label"] for tr in D["trajs"]}
        rows = [r for r in map(json.loads, E.fn(t, "a", b).read_text().splitlines()) if not r.get("dropped")]
        tid = np.array([D["items"][r["i"]]["tid"] for r in rows]); py, pn = (np.array([r[k] for r in rows]) for k in "yn"); pc = py / np.maximum(py + pn, 1e-9); ok = np.clip(py + pn, 1e-3, 1)
        for rel in rels:
            m = np.array([x.split(":")[0] == rel for x in tid]); T, inv = np.unique(tid[m], return_inverse=True); y = np.array([L[x] for x in T]); c = pc[m]
            mx = lambda v: (lambda o: (np.maximum.at(o, inv, v), o)[1])(np.full(len(T), -9.))
            V = []
            for _ in range(R):
                k = rng.binomial(4, c); g = mx(ang(k, 4 - k)[:, :8].mean(1)); k = rng.binomial(32, c); s = ang(k, 32 - k); V.append({"geo": g, **{q: mx(s[:, j]) for j, q in enumerate(ids)}})
            for a in V[0]: M.setdefault(a, []).append(np.mean([E.auc(y, v[a]) for v in V]))
            B = [i for i in (rng.integers(len(y), size=len(y)) for _ in range(BS)) if 0 < y[i].sum() < len(i)][:BS - 5]
            for q in ids: D_.setdefault(q, []).append([E.auc(y[i], V[n % R]["geo"][i]) - E.auc(y[i], V[n % R][q][i]) for n, i in enumerate(B)])
            asked.append([float((4 / ok[m][:, :8]).sum(1).mean()), float((32 / ok[m][:, 8]).mean())])
    out[t] = {"per_set": {a: np.round(v, 4).tolist() for a, v in M.items()}, "mean": {a: round(float(np.mean(v)), 4) for a, v in M.items()}, "geo-": {q: [round(float(np.mean(M["geo"]) - np.mean(M[q])), 4)] + np.percentile(np.mean(v, 0), [2.5, 97.5]).round(4).tolist() for q, v in D_.items()}, "asked geo, ck per set": np.round(asked, 1).tolist()}
    print(t, json.dumps(out[t]))
open("/home/arya/geodistill/results/diag_ext_retry.json", "w").write(json.dumps(out, indent=1))
