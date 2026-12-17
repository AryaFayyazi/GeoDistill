#!/usr/bin/env python
"""Exploratory, used families, held out by family. Why the V4 set does not pass for Qwen3.8: sampling noise, question choice, or no extra signal?"""
import json, numpy as np, geo_v4 as V, geo_v3_screen as S
Z = V.Screen(S.TEACH); Q, ids = S.bank(); sg = np.array([x for _, x in Q]); F_ = np.unique(Z.tf); fo = (np.random.default_rng(8101).permutation(len(F_)) % 5)[np.searchsorted(F_, Z.tf)]
EX, LG = {}, {}
for t in Z.TE:
    P = json.loads((V.OUT / f"teacher_reads_v3screen_{t}.json").read_text()); a, b = (np.array([P[k][i] for k in Z.keys]) for i in (0, 1)); p = np.clip(a / np.maximum(a + b, 1e-12), 0, 1); p = np.where(sg > 0, p, 1 - p); EX[t] = 2 * np.arcsin(np.sqrt(p)); q = np.clip(p, 1e-6, 1 - 1e-6); LG[t] = np.log(q / (1 - q))
def cv(sel, sc, te):  # sel(train mask) -> chosen questions; sc(chosen) -> per-template AUC
    r = np.zeros(len(fo))
    for f in range(5): m = fo == f; r[m] = sc(sel(~m))[m]
    return r
def greedy(E, TT, m, k):
    s = []
    for _ in range(k): c = {q: np.mean([Z.sc(Z.tauc(E[t][:, s + [q]].sum(1)), m) for t in TT]) for q in range(len(ids)) if q not in s}; s.append(max(c, key=c.get))
    return s
rng = np.random.default_rng(8110); B = [np.concatenate([np.where(Z.tf == f)[0] for f in rng.choice(F_, len(F_))]) for _ in range(2000)]
def ci(d): return "%+.4f [%+.4f, %+.4f]" % (Z.sc(d), *np.percentile([(d[i] * Z.w[i]).sum() / Z.w[i].sum() for i in B], [2.5, 97.5]))
for t in Z.TE:
    print("==", t); one = Z.tauc(Z.A32[t][:, ids.index("q4")]); onex = Z.tauc(EX[t][:, ids.index("q4")]); onel = Z.tauc(LG[t][:, ids.index("q4")]); print(" q4 x32 %.4f exact angle %.4f exact logit %.4f" % (Z.sc(one), Z.sc(onex), Z.sc(onel)))
    top = sorted(((Z.sc(Z.tauc(EX[t][:, q])), ids[q]) for q in range(len(ids))), reverse=True)[:6]; print(" best exact singles", [(i, round(v, 3)) for v, i in top])
    for nm, E in (("angle", EX), ("logit", LG)):
        for TT, lab in ((Z.TE, "both teachers"), ((t,), "this teacher")):
            for k in (2, 3, 4, 8): r = cv(lambda m: greedy(E, TT, m, k), lambda s: Z.tauc(E[t][:, s].sum(1)), None); print(f"  exact {nm} set{k} chosen on {lab}: {Z.sc(r):.4f} vs q4 exact {ci(r - onex)}", flush=True)
    for k, n in ((2, 16), (4, 8), (8, 4)):
        sel = [greedy(EX, (t,), fo != f, k) for f in range(5)]; r = np.mean([cv(lambda m: sel[int(np.where([((fo != f) == m).all() for f in range(5)])[0][0])], lambda s: Z.tauc(Z.ang(t, n)[:, s].sum(1)), None) for _ in range(5)], 0); print(f"  sampled set{k}x{n} chosen on this teacher: {Z.sc(r):.4f} vs q4x32 {ci(r - one)}", flush=True)
    sp = np.array([k.split("|")[0] for k in Z.keys]); 
    w = {f: Z.sc(onex, Z.tf == f) for f in F_}; print("  q4 exact: share of families below .8:", round(float(np.mean([v < .8 for v in w.values()])), 3), "lowest", sorted((round(v, 2), f) for f, v in w.items())[:8])
