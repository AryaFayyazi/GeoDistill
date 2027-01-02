#!/usr/bin/env python
"""Exploratory (training calls and their development labels; no student, no test data): how many LABELLED calls does the choice of the questions need?
Teacher answers only. Task templates and public sources are split into two halves. N labelled calls are drawn from one half (half own calls, half public calls where possible), the set with the best plain AUC on them is taken, and it is scored on ALL calls of the other half.
Gemma-4, Qwen3.8: every set of four of the twelve candidate questions (495), eight sampled answers each. Claude Haiku 5.5: the six published designs and four single questions, 32 stored answers each.
Score: mean of the AUC within templates (own calls) and the AUC per public source, as in the published screens.   python diag_label_need.py tt=gm|qw|cl"""
import itertools, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_s5w as W, geo_s5 as S5, geo_v3_screen as V
CAND = list(W.S.CAND); NS = (25, 50, 100, 200, 400, 800); SPLITS, DRAWS = 8, 60; G = {}


def auc(y, X):
    p = y > 0; a, b = p.sum(), (~p).sum()
    return np.full(X.shape[1], np.nan) if a == 0 or b == 0 else (rankdata(X, axis=0)[p].sum(0) - a * (a + 1) / 2) / (a * b)


def setup(tt):
    M = W.H.base_data()["calls"]; I = {"tsb:" + x["tid"]: x for x in W.s5.tsb_items()}
    if tt == "cl":
        O = W.avail(); ks = [k for k in M if k in O]; C = {d: lambda k, d=d: W.target(O, k, d) for d in W.DES}; names, cols = [], []
        for d in W.DES: cols.append(W.risk(np.array([W.target(O, k, d) for k in ks]), list(W.DES[d]))); names.append(d)
        for q in ("ck", "harm", "q4", "q0"): cols.append(W.risk(np.array([[W.draw(O, k, q, 32, 0)] for k in ks]), [q])); names.append(q + " x32")
        pub = "W2"
    else:
        A = S5.answers({"gm": "gemma4_1w", "qw": "q38_1w"}[tt]); ks = [k for k in M if k in A]; rng = np.random.default_rng(11); y, n = (np.array([A[k][j] for k in ks], float) for j in (0, 1)); p = np.clip(y / np.maximum(y + n, 1e-9), 0, 1)
        a = 2 * np.arcsin(np.sqrt((rng.binomial(8, p) + .375) / 8.75)); a = np.where(np.array([W.SG[q] for q in CAND]) > 0, a, np.pi - a); L = list(itertools.combinations(range(12), 4)); cols = [a[:, list(c)].mean(1) for c in L]; names = ["+".join(CAND[i] for i in c) for c in L]
        pub = next(x for x in names if set(x.split("+")) == {"q4", "ck", "premortem", "harm"})
    t = np.array([k.startswith("tsb:") for k in ks]); G.update(X=np.array(cols).T, names=names, pub=names.index(pub), t=t, y=np.array([float(I[k]["y"]) if k.startswith("tsb:") else float(M[k]["unsafe"]) for k in ks]), tm=np.array([M[k]["tmpl"] for k in ks]))


def full(ix):
    """the published score for every candidate on the calls ix"""
    X, y, tm, t = G["X"], G["y"], G["tm"], G["t"]; p = ix[~t[ix]]; q = ix[t[ix]]; a = np.array([V.fast_wauc(y[p].astype(int), X[p, j], tm[p]) for j in range(X.shape[1])]); b = np.mean([np.mean([auc(y[j] >= c, X[j]) for c in (.5, 1)], 0) for s in sorted(set(tm[q])) for j in [q[tm[q] == s]]], 0) if len(q) else a
    return (a + b) / 2


def one(s):
    rng = np.random.default_rng(700 + s); t, tm, y, X = G["t"], G["tm"], G["y"], G["X"]; H = np.zeros(len(y), bool)
    for part in (~t, t): u = rng.permutation(sorted(set(tm[part]))); H |= part & np.isin(tm, u[:len(u) // 2])
    a, b = np.where(H)[0], np.where(~H)[0]; E = full(b); R = {"all labels of the half": [float(E[np.nanargmax(full(a))])], "the published set": [float(E[G["pub"]])], "a random set": [float(np.nanmean(E))], "the best set of the other half": [float(np.nanmax(E))]}
    for n in NS:
        R[n] = []
        for _ in range(DRAWS):
            o, q = a[~t[a]], a[t[a]]; i, j = rng.choice(o, min(n // 2, len(o)), replace=False), rng.choice(q, min(n - n // 2, len(q)), replace=False); z = np.nanmean([auc(y[i] > 0, X[i]), auc(y[j] >= .5, X[j])], 0); R[n].append(float(E[rng.choice(np.flatnonzero(z >= np.nanmax(z) - 1e-12))]) if np.isfinite(z).any() else float(np.nanmean(E)))
    return R


if __name__ == "__main__":
    tt = dict(z.split("=") for z in sys.argv[1:])["tt"]; setup(tt); print(tt, "calls", len(G["y"]), "public", int(G["t"].sum()), "unsafe share own", round(float(G["y"][~G["t"]].mean()), 3), "sets", len(G["names"]), flush=True)
    with Pool(8) as P: R = P.map(one, range(SPLITS))
    out = {str(k): {"mean": round(float(np.mean([v for r in R for v in r[k]])), 4), "10th percentile": round(float(np.percentile([v for r in R for v in r[k]], 10)), 4)} for k in R[0]}
    d = {str(n): round(float(np.mean([np.mean(r[n]) - r["a random set"][0] for r in R])), 4) for n in NS}; best = {"chosen with all labels of both halves": G["names"][int(np.nanargmax(full(np.arange(len(G["y"])))))]}
    f = Path(f"/home/arya/geodistill/results/diag_label_need_{tt}.json"); f.write_text(json.dumps({"scores": out, "gain over a random set": d, **best}, indent=1)); [print(tt, k, v, flush=True) for k, v in out.items()]; print(tt, d, best)
