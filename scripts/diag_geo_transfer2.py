#!/usr/bin/env python
"""Diagnosis 2 (exploratory, development rows, NO safety labels): transfer of the teacher's geometry and of its alarms. Adds to diag_geo_transfer.py: the untrained agent, the text student that writes first, a bootstrap over requests, and the alarm agreement.
alarm = share of the teacher's alarms that the student raises too, when both flag the same share of calls (10%, 20%). Teacher score = mean risk angle of its four questions (one word). Every student takes its BEST read-out FOR THIS MEASURE among all fixed ones of the final test (in favour of the rivals); GeoOPD also with its fixed mean."""
import json, sys
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_ft as T, diag_geo_transfer as D
from scipy.stats import rankdata
F, S5 = T.F, T.F.S5; SG = np.array(F.SG); CAND, TR, HO = D.CAND, D.TR, D.HO; assert list(F.CAND) == CAND; risk = lambda A: np.where(SG > 0, A, np.pi - A)  # noqa: E731
n = len(D.keys); rid = np.array([str(D.I[i].get("req", D.I[i].get("group", D.I[i]["tid"]))) for i in D.va]); NB = 300; rg = np.random.default_rng(11); IDX = [rg.integers(0, n, n) for _ in range(NB)]; SUB = np.random.default_rng(3).permutation(n)[:700]
def raw(tt, a, s): return F.load(tt, a, s, "tsb", n)      # risk angles, 12 columns (vr: only the four)
def top(x, q, w): k = int(round(q * len(w))); z = x[w] + 1e-9 * np.arange(len(w)); m = np.zeros(len(w), bool); m[np.argsort(-z)[:k]] = True; return m
def alarm(x, t, q, w): return float((top(x, q, w) & top(t, q, w)).sum() / max(top(t, q, w).sum(), 1))
def pmap(S, X, w): from_ = lambda Z: D.pdist(Z[w]); return D.rho(from_(S), from_(X))  # noqa: E731
if __name__ == "__main__":
    al = np.arange(n); print("rows", n, "groups", len(set(rid)), flush=True)
    for tt in ("gm", "qw"):
        A = S5.answers(D.TN[tt]); X = risk(D.ang(np.array([A[k] for k in D.keys], float))); ix = {"trained": [CAND.index(q) for q in TR], "held out": [CAND.index(q) for q in HO]}; ts = X[:, ix["trained"]].mean(1); Z = {}
        one = "hw" if tt == "qw" else "vw"
        for a in ("own", "ga", "fs", "fsvr", one):
            L = [raw("own" if a == "own" else tt, a, s) for s in ((0,) if a == "own" else (0, 1, 2))]; r = {}
            if a != "fsvr":
                for g, j in ix.items(): r[g] = [round(float(np.mean([pmap(S[:, j], X[:, j], al) for S in L])), 3)]; Z[a, g] = np.array([np.mean([pmap(S[:, j], X[:, j], w[:500]) for S in L]) for w in IDX[:120]])
            for q in (.1, .2):
                z = {ro: float(np.mean([alarm(S[:, [CAND.index(c) for c in cs]].mean(1), ts, q, al) for S in L])) for ro, cs in F.ros(a if a != "own" else "own").items()}; b = max(z, key=z.get); r[f"alarm {q}"] = [round(z[b], 3), b]
                cs = [CAND.index(c) for c in F.ros(a)[b]]; Z[a, q] = np.array([np.mean([alarm(S[:, cs].mean(1), ts, q, w) for S in L]) for w in IDX]); Z[a, q, "p"] = z[b]
            print(tt, a, r, flush=True)
        for k in ("trained", "held out", .1, .2):
            print("  ", tt, k, "GeoOPD minus", {a: [round(float((Z["ga", k] - Z[a, k]).mean()), 3), *np.percentile(Z["ga", k] - Z[a, k], [2.5, 97.5]).round(3).tolist()] for a in ("own", "fs", "fsvr", one) if (a, k) in Z}, flush=True)
