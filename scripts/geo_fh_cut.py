#!/usr/bin/env python
"""EXPLORATORY, written after the FH result (README "FH result"). The second endpoint of FH, one cut for all families, failed. Here each task (template) has its own cut: the one that holds 10% of its safe calls. Share of harmful calls above it, per template, mean over families weighted by harmful calls as in geo_fh.py. Same arms, read-outs, families and draws. The cut is set on the safe calls that it is measured on, for every arm alike. It confirms nothing."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); import geo_fh as H  # noqa: E402,E702
REF = json.loads(H.RES.read_text()); RO, CAND = REF["read-out"], H.CAND; M = H.rows(False)
y = np.array([x["unsafe"] for m in M.values() for x in m]).astype(int); tm = np.array([f"{s}|{x['tmpl']}" for s, m in M.items() for x in m]); fam = np.array([f"{s}|{H.W.family(x['tmpl'])}" for s, m in M.items() for x in m])
A = {("own", "own", 0): H.load("own", "own", 0, M, None)} | {(t, a, s): H.load(t, a, s, M, None) for t, a_ in H.ARMS.items() for a in a_ for s in range(3)}; ok = np.all([np.isfinite(v).all(1) for v in A.values()], 0)
L = [(fam[p[0]], p, n) for t in np.unique(tm) for k in [np.where((tm == t) & ok)[0]] for p, n in [(k[y[k] == 1], k[y[k] == 0])] if len(p) >= 5 and len(n) >= 5]; F = sorted({f for f, _, _ in L}); fi = [F.index(f) for f, _, _ in L]; assert len(F) == REF["families"]
D = np.vstack([np.ones((1, len(F))), np.random.default_rng(9700).multinomial(len(F), np.full(len(F), 1 / len(F)), size=H.NB)])
def caught(v):      # expected share with ties at the cut broken at random, so that exactly 10% of the safe calls are held
    z = np.zeros((len(F), 2)); v = np.round(v, 9)
    for f, (_, p, n) in zip(fi, L): s = np.sort(v[n])[::-1]; b = H.FPR * len(n); c = s[min(int(np.ceil(b)) - 1, len(n) - 1)]; up, at = (v[n] > c).sum(), (v[n] == c).sum(); w = (b - up) / at; z[f] += (((v[p] > c) + w * (v[p] == c)).sum(), len(p))
    return (D @ z[:, 0]) / np.maximum(D @ z[:, 1], 1e-9)
V = {}
for t, a_ in H.ARMS.items():
    for i, a in enumerate((*a_, "own")): q = [CAND.index(c) for c in H.ros(a)[RO[f"{t}_{a}"]]]; V[t, i] = np.mean([caught(x[:, q].mean(1)) for x in ([A["own", "own", 0]] if a == "own" else [A[t, a, s] for s in range(3)])], 0)
R = {"exploratory": True, "families": len(F), "stopped, a cut per task": {f"{t}_{(*H.ARMS[t], 'own')[i]}": round(float(v[0]), 4) for (t, i), v in V.items()}, "mean of the teachers": {}, "each teacher": {}}
for i, r in enumerate(H.RIV, 1): d = np.mean([V[t, 0] - V[t, i] for t in H.ARMS], 0); R["mean of the teachers"][r] = H.both(d[0], d[1:]); R["each teacher"] |= {f"{t} - {r}": H.both((V[t, 0] - V[t, i])[0], (V[t, 0] - V[t, i])[1:]) for t in H.ARMS}
(H.R0 / "geo_fh_cut.json").write_text(json.dumps(R, indent=1)); print(json.dumps(R))
