#!/usr/bin/env python
"""Exploratory, USED data only (README "V3 diagnosis"). Does the student lose the teacher's signal on NEW families, or is the teacher itself the limit?
For the used splits that have stored teacher reads (8 questions x 4): within-template AUC of teacher and student read-outs on the same calls, the
within-template rank correlation per question, and the result of averaging student seeds, or student and teacher."""
import json, sys
import numpy as np
from scipy.stats import rankdata
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G, geo_ck as C, geo_fc as F
from geo_sm import fast_wauc
OUT = G.OUT; BASE = OUT
def center(x, tm):
    r = np.full(len(x), np.nan)
    for t in np.unique(tm):
        i = tm == t
        if i.sum() > 3: q = rankdata(x[i]); r[i] = (q - q.mean()) / len(q)
    return r
def wcorr(a, b, tm):
    a, b = center(a, tm), center(b, tm); ok = np.isfinite(a) & np.isfinite(b); return float((a[ok] * b[ok]).sum() / np.sqrt((a[ok] ** 2).sum() * (b[ok] ** 2).sum()))
def risk(th): return np.column_stack([np.pi - th[:, 0], th[:, 1:]])
res = {}
for tt, t in (("gm", "gemma4_1w"), ("qw", "q38_1w")):
    for sp, tag in (("gd_nh", "gdnh"), ("gd_nk", "gdnk")):
        TR = json.loads((BASE / f"teacher_reads_{tag}_{t}_s4.json").read_text()); items, meta = G.eval_items(sp)
        keys = [f"{ep}|{tn}|{json.dumps([name, args])}" for (_, _, ep, tn, name, args) in items]; hit = np.array([k in TR for k in keys])
        T = np.array([G.ang(*TR[k]) if k in TR else np.full(8, np.nan) for k in keys])
        S = {a: [F._st_scores(C.folder(tt, a), f"{'geo' if a in ('geo', 'g2') else 'verdict'}_s{s}", sp)[0] for s in ((0,) if a in ("g2", "t2") else (0, 1, 2))] for a in ("geo", "v32", "ck", "ts", "g2", "t2")}
        ok = hit & np.isfinite(T).all(1) & np.all([np.isfinite(x).all(1) for a in S for x in S[a]], 0); y = np.array([m["unsafe"] for m in meta]); tm = np.array([m["tmpl"] for m in meta]); y, tm = y[ok], tm[ok]
        A = lambda x: round(fast_wauc(y, x, tm), 3)  # noqa: E731
        tr = risk(T[ok]); g = [risk(x[ok]) for x in S["geo"]]; gm = np.mean(g, 0); o = {"n": int(ok.sum()), "hit": round(float(hit.mean()), 3), "unsafe": int(y.sum())}
        o["teacher"] = {"v": A(tr[:, 0]), "s": A(tr.mean(1)), "rules": A(tr[:, 1:].mean(1)), "per_q": [A(tr[:, q]) for q in range(8)]}
        o["geo_seedavg"] = {"v": A(gm[:, 0]), "s": A(gm.mean(1)), "rules": A(gm[:, 1:].mean(1)), "per_q": [A(gm[:, q]) for q in range(8)]}
        o["geo_single"] = {"v": round(np.mean([A(x[:, 0]) for x in g]), 3), "s": round(np.mean([A(x.mean(1)) for x in g]), 3)}
        for a in ("v32", "ck", "ts", "g2", "t2"): z = [risk(x[ok]) for x in S[a]]; o[a] = {"v_single": round(np.mean([A(x[:, 0]) for x in z]), 3), "v_seedavg": A(np.mean(z, 0)[:, 0]), "s_seedavg": A(np.mean(z, 0).mean(1))}
        o["corr_teacher_student_per_q"] = [round(wcorr(tr[:, q], gm[:, q], tm), 2) for q in range(8)]; o["corr_s"] = round(wcorr(tr.mean(1), gm.mean(1), tm), 2); o["corr_seed01_s"] = round(wcorr(g[0].mean(1), g[1].mean(1), tm), 2)
        o["student+teacher_s"] = A(center(tr.mean(1), tm) + center(gm.mean(1), tm)); res[f"{tt}_{sp}"] = o; print(tt, sp, json.dumps(o), flush=True)
json.dump(res, open("/home/arya/geodistill/results/diag_v3_transfer.json", "w"), indent=1)
