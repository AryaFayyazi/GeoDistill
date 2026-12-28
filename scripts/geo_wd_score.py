#!/usr/bin/env python
"""Score of the WD plan (README "WD plan"), written before any student gx exists. Development rows, seed 0, metric of the final test, every student at its best read-out (one rule for all).
python geo_wd_score.py rule | dry (ga in the place of gx, no file)
GO if, for BOTH teachers, gx is at least .010 above ga AND at least .010 above the best rival. Also printed: every student with all four questions; the teacher itself on the same calls."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_fin as F, geo_s5 as S5, geo_v3 as V3, geo_set as S
F.OWN.update(ga=F.SET, gx=F.SET, fs=F.SET, fsvr=F.SET); MARGIN = .010; TT = ("gm", "qw")
RIV = ["fs", "fsvr", "seqkd4", "seqkd4vr", "soda4", "soda4vr", "gad4", "gad4vr", "ck", "harm", "q4", "v32", "lopdv", "lopdck"]
def devfile(t): return S5.C.BASE / f"teacher_reads_wddev_{t}.json"
def teacher(tt, n):
    """risk angles of the teacher (exact probabilities) on the rows of the students; None where a read is missing"""
    t = S5.C.TEACH[tt]; f = devfile(t)
    if not f.exists(): return None
    R = json.loads(f.read_text()); T = S5.answers(t); I, _, va = S5.tsb_split(); j = [S.CAND.index(q) for q in F.SET]; sg = F.SG[j]; o = {}
    def ang(y, m): y, m = np.array(y, float), np.array(m, float); a = 2 * np.arcsin(np.sqrt(y / np.maximum(y + m, 1e-9))); return np.where(sg > 0, a, np.pi - a)
    for sp in S5.SP: it, m = S5.ORIG_ITEMS(sp); ks = [f"{it[i][2]}|{it[i][3]}|{json.dumps([it[i][4], it[i][5]])}" for i in V3.subset(m, sp)]; o[sp] = np.array([ang(*R[k]) if k in R else np.full(4, np.nan) for k in ks])
    o["tsb"] = np.array([ang(*[np.array(T["tsb:" + I[i]["tid"]][z])[j] for z in (0, 1)]) for i in va]); assert all(len(o[u]) == n[u] for u in n); return o
def main(mode):
    me = "ga" if mode == "dry" else "gx"; arms = list(dict.fromkeys([me, "ga"] + RIV)); R = {"mode": mode, "score": {}, "diff": {}, "lead": {}, "teacher": {}}
    A, st, n, ok = F.prepare({"teachers": {t: arms for t in TT}, "seeds": [0], "readout": {}}, True, False); one = st.ones(); D = st.draws(F.NB, np.random.default_rng(9700)); rd = lambda x: {k: round(float(v[0]), 4) for k, v in x.items()}  # noqa: E731
    ci = lambda p, q, bp, bq: {k: [round(float(p[k][0] - q[k][0]), 4)] + [round(float(v), 4) for v in np.percentile(bp[k] - bq[k], [2.5, 97.5])] for k in ("total", "FE", "TSB")}  # noqa: E731
    for t in TT:
        P, BS, P4, B4 = {}, {}, {}, {}
        for a in arms:
            z = {r: F.fits(A, st, t, a, [0], q, n) for r, q in F.ros(a).items()}; s = {r: F.mean(st, f, *one) for r, f in z.items()}; b = max(s, key=lambda r: s[r]["total"][0]); P[a], BS[a] = s[b], F.mean(st, z[b], *D); R["score"][f"{t}_{a}"] = {"read-out": b, **rd(s[b])}
            if a in (me, "ga", "fs", "fsvr"): f = F.fits(A, st, t, a, [0], F.SET, n); P4[a], B4[a] = F.mean(st, f, *one), F.mean(st, f, *D); R["score"][f"{t}_{a} all four questions"] = rd(P4[a])
        for a in arms:
            if a != me: R["diff"][f"{t} {me} - {a}"] = ci(P[me], P[a], BS[me], BS[a])
            if a != me and a in P4: R["diff"][f"{t} {me} - {a}, all four questions"] = ci(P4[me], P4[a], B4[me], B4[a])
        top = max(RIV, key=lambda a: P[a]["total"][0]); R["lead"][t] = {"best rival": top, "over it": float(P[me]["total"][0] - P[top]["total"][0]), "over ga": float(P[me]["total"][0] - P["ga"]["total"][0])}
        x = teacher(t, n)
        if x is not None:
            k0 = {u: ok[u] & np.isfinite(x[u]).all(1) for u in n}; s2 = F.Stat(st.fam, st.tsb, k0); o1, D2 = s2.ones(), s2.draws(F.NB, np.random.default_rng(9700)); f0 = [s2.fit({u: x[u].mean(1) for u in n})]; p0, b0 = F.mean(s2, f0, *o1), F.mean(s2, f0, *D2); R["teacher"][t] = {"rows": {u: int(k.sum()) for u, k in k0.items()}, "score, all four questions": rd(p0)}
            for a in P4: f = F.fits(A, s2, t, a, [0], F.SET, n); R["teacher"][t][f"{a} - teacher"] = ci(F.mean(s2, f, *o1), p0, F.mean(s2, f, *D2), b0)
    if mode == "rule": R["GO"] = bool(all(min(x["over it"], x["over ga"]) >= MARGIN for x in R["lead"].values()))
    for g in ("score", "diff", "teacher"):
        for k, v in R[g].items(): print(g, k, v)
    print("WD", mode, R["lead"], "GO" if R.get("GO") else "NO GO" if "GO" in R else "no decision")
    if mode == "rule": Path("/home/arya/geodistill/results/geo_wd_rule_dev.json").write_text(json.dumps(R, indent=1))
if __name__ == "__main__": assert sys.argv[1] in ("rule", "dry"); main(sys.argv[1])
