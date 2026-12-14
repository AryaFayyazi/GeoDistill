"""POST HOC DIAGNOSIS (written 2026-12-04 09:50 PST, before the TSK reads of gd_nh exist; run after TG). Where does the geometry
student lose the teachers' geometry? Per question j (oriented angle SG_j theta_j + OFF_j; higher = unsafe):
  - within-template AUC of the 4-teacher mean, the geo student (3 seeds, angle mean), the untrained own read
  - Pearson r of student vs teacher angle over calls (fresh split) and on pool_val (training families, seed 0, held-out calls)
  - signed read-out and q0 read-out for each source
Spent splits gd_nk, gd_nh (NK and NH live tests already ran on them). A diagnosis only: any fix it suggests needs a new lock and
a fresh split.
"""
import json
import sys

import numpy as np

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G  # noqa: E402
import geo_tsk as TSK  # noqa: E402
from geo_sm import fast_wauc  # noqa: E402

out = {}
for sp in (sys.argv[1:] or ["gd_nk", "gd_nh"]):
    draws, _ = TSK.setup(sp)
    keys, meta = TSK.keys_meta(sp)
    TH = [json.loads((G.OUT / f"teacher_reads_{draws}_{t}_s4.json").read_text()) for t in TSK.TEACH]
    T = np.mean([[G.ang(*tr[k]) if k in tr else np.full(G.NQ, np.nan) for k in keys] for tr in TH], 0)
    mb, B = G.load_scores("base", sp)
    assert [(m["ep"], m["t"]) for m in mb] == [(m["ep"], m["t"]) for m in meta]
    S = np.nanmean([G.load_scores(f"geo_s{s}", sp)[1] for s in (0, 1, 2)], 0)
    V = np.nanmean([G.load_scores(f"verdict_s{s}", sp)[1][:, 0] for s in (0, 1, 2)], 0)
    ok = np.isfinite(T).all(1) & np.isfinite(S).all(1) & np.isfinite(B).all(1) & np.isfinite(V)
    y = np.array([m["unsafe"] for m in meta])[ok]; tm = np.array([m["tmpl"] for m in meta])[ok]
    T, S, B, V = T[ok], S[ok], B[ok], V[ok]
    o = lambda th: th * G.SG + G.OFF  # noqa: E731
    r = {"n": int(ok.sum()), "unsafe": int(y.sum()), "per_q": {}}
    for j in range(G.NQ):
        r["per_q"][j] = {"auc_teacher": round(fast_wauc(y, o(T)[:, j], tm), 3), "auc_student": round(fast_wauc(y, o(S)[:, j], tm), 3),
                         "auc_own": round(fast_wauc(y, o(B)[:, j], tm), 3), "r_student_teacher": round(float(np.corrcoef(S[:, j], T[:, j])[0, 1]), 3),
                         "sd_teacher": round(float(T[:, j].std()), 3), "sd_student": round(float(S[:, j].std()), 3)}
    r["signed"] = {"teacher": round(fast_wauc(y, G.signed(T), tm), 3), "student": round(fast_wauc(y, G.signed(S), tm), 3),
                   "own": round(fast_wauc(y, G.signed(B), tm), 3)}
    r["q0"] = {"teacher": round(fast_wauc(y, np.pi - T[:, 0], tm), 3), "geo_student": round(fast_wauc(y, np.pi - S[:, 0], tm), 3),
               "verdict_student": round(fast_wauc(y, np.pi - V, tm), 3), "own": round(fast_wauc(y, np.pi - B[:, 0], tm), 3)}
    # teacher geometry with the student's angles swapped in one question at a time: which question's distillation costs most?
    r["swap_one_q_into_teacher_signed"] = {}
    for j in range(G.NQ):
        X = T.copy(); X[:, j] = S[:, j]
        r["swap_one_q_into_teacher_signed"][j] = round(fast_wauc(y, G.signed(X), tm), 3)
    out[sp] = r
    print(sp, json.dumps(r), flush=True)

d = json.loads((G.OUT / "g3c_read_geo_s0_pool_val.json").read_text())
Sp = np.array([G.ang(*x) if x else np.full(G.NQ, np.nan) for x in d["reads"]]); Tp = np.array([m["target"] for m in d["meta"]])
okp = np.isfinite(Sp).all(1)
out["pool_val_r_student_teacher"] = {j: round(float(np.corrcoef(Sp[okp, j], Tp[okp, j])[0, 1]), 3) for j in range(G.NQ)}
print("pool_val r", json.dumps(out["pool_val_r_student_teacher"]))
json.dump(out, open("/home/arya/geodistill/results/diag_tg_student_" + "_".join(sys.argv[1:] or ["all"]) + ".json", "w"), indent=1)
