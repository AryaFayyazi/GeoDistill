#!/usr/bin/env python
"""Exploratory, USED data (README "V3 screen result"). Is there room in the question bank if the set is chosen WITH development labels?
5-fold cross-fitting by harm family: choose on 4 folds, score on the held-out fold. The single-question baseline gets the same labels and folds.
python diag_v3_headroom.py teachers=gemma4_1w[,q38_1w]   (two teachers: ONE common set, chosen on the mean of both)"""
import json, sys
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_v3_screen as S, geo_wf as W
kw = dict(x.split("=", 1) for x in sys.argv[1:]); TE = kw["teachers"].split(","); rows = json.loads(S.KEYS.read_text()); Q, ids = S.bank(); sg = np.array([s for _, s in Q]); nq = len(Q)
E_ = np.array([r["split"] != "pool" for r in rows]); tm = np.array([r["split"] + ":" + r["tmpl"] for r in rows])[E_]; y = np.array([r["unsafe"] for r in rows])[E_]; fam = np.array([W.family(r["tmpl"]) for r in rows])[E_]
T = np.unique(tm); I = [(np.where((tm == t) & (y == 1))[0], np.where((tm == t) & (y == 0))[0]) for t in T]; tf = np.array([fam[i[0][0]] for i in I]); w = np.array([len(i[0]) for i in I], float)
YY = {}
for t in TE:
    R = json.loads((S.OUT / f"teacher_reads_v3screen_{t}_s32.json").read_text()); a = np.rint(np.array([R[r["k"]][0] for r in rows]) - .375).astype(int)[E_]; b = np.rint(np.array([R[r["k"]][1] for r in rows]) - .375).astype(int)[E_]; YY[t] = (np.where(sg > 0, a, b), a + b)
rng = np.random.default_rng(8000)
def ang(t, n):
    Y, M = YY[t]; m = np.minimum(n, M); k = rng.hypergeometric(Y, M - Y, m); return 2 * np.arcsin(np.sqrt((k + .375) / (m + .75)))
def taucs(x):
    o = np.empty(len(T))
    for j, (u, s) in enumerate(I): d = x[u][:, None] - x[s][None]; o[j] = (d > 0).mean() + .5 * (d == 0).mean()
    return o
A4 = {t: [ang(t, 4) for _ in range(8)] for t in TE}; A32 = {t: ang(t, 32) for t in TE}; EV = {t: [ang(t, 4) for _ in range(8)] for t in TE}   # separate draws for choice and scoring
def sc(x, mask): return float((x[mask] * w[mask]).sum() / w[mask].sum())
def greedy(mask, k, pool, reps=1):
    sel = []
    for _ in range(k):
        c = {q: np.mean([sc(taucs(sum(A4[t][0][:, p] for p in sel) + A4[t][0][:, q]), mask) for t in TE]) for q in pool if sel.count(q) < reps}; sel.append(max(c, key=c.get))
    return sel
F = np.unique(tf); folds = rng.permutation(len(F)) % 5; fo = folds[np.searchsorted(F, tf)]
res = {k: {t: np.zeros(len(T)) for t in TE} for k in ("set8", "set8rep", "set4x8", "one32", "old8", "v2", "q4x32")}; picks = []
def ev(t, sel):   # the j-th copy of a question uses its own 4 answers (draw j)
    x = 0
    for p in set(sel):
        for j in range(sel.count(p)): x = x + EV[t][j][:, p]
    return taucs(x)
for f in range(5):
    tr, te = fo != f, fo == f; s8 = greedy(tr, 8, range(nq)); s8r = greedy(tr, 8, range(nq), 4); s4 = greedy(tr, 4, range(nq)); one = max(range(nq), key=lambda q: np.mean([sc(taucs(A32[t][:, q]), tr) for t in TE])); picks.append({"set8": [ids[q] for q in s8], "one": ids[one]})
    for t in TE:
        for k, v in (("set8", ev(t, s8)), ("set8rep", ev(t, s8r)), ("set4x8", ev(t, s4 * 2)), ("one32", taucs(A32[t][:, one])), ("old8", ev(t, list(range(8)))), ("v2", ev(t, [8] + list(range(1, 8)))), ("q4x32", taucs(A32[t][:, 4]))): res[k][t][te] = v[te]
for p in picks: print(p)
B = [np.concatenate([np.where(tf == f)[0] for f in rng.choice(F, len(F))]) for _ in range(1000)]
for t in TE:
    print(t, {k: round(sc(v[t], np.ones(len(T), bool)), 4) for k, v in res.items()})
    for b in ("one32", "old8", "v2"): d = res["set8"][t] - res[b][t]; print("   set8 -", b, round(float((d * w).sum() / w.sum()), 4), np.round(np.percentile([(d[i] * w[i]).sum() / w[i].sum() for i in B], [2.5, 97.5]), 4))
full = greedy(np.ones(len(T), bool), 8, range(nq)); print("chosen on ALL used families", [ids[q] for q in full], {t: round(sc(ev(t, full), np.ones(len(T), bool)), 4) for t in TE})
