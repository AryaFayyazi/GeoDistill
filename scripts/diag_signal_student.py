#!/usr/bin/env python
"""Post hoc, development, stored files only: does the quality of the teacher's targets predict the quality of the student? One point = one seed-0 student of S5, S5L or S5H.
x: AUC of the teacher's target on the training calls (pool: within-template; TS-Bench rows: mean over sources and label cuts). y: AUC of the student on development calls it did not train on (FAM; TSB).
The student score uses the arm's OWN question(s), no choice among read-outs. No label is used in training."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, pearsonr
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_fin as F, geo_s5 as S5, geo_v3_screen as V, geo_tsb as T, geo_s5h as H
from sklearn.metrics import roc_auc_score as AUC
H.S5(); CAND = F.CAND; A = {"gm": ("g5", "t5", "q4", "ck", "harm", "v32", "g8", "lopdv", "lopdck", "wg5"), "cl": ("g5", "t5", "q4", "ck", "ckx", "harm", "v32")}; A["qw"] = A["gm"]
OWN = dict(F.OWN, g8=F.Q8, wg5=F.SET); F.OWN.update(OWN); I = {"tsb:" + x["tid"]: x for x in S5.tsb_items()}; SG = {q: s for q, (_, s) in zip(CAND, S5.CQ)}
def risk(x, q): x = np.array(x, float); s = np.array([SG[a] for a in q]); return np.where(s > 0, x, np.pi - x).mean(-1)
fam, tsb = F.labels(True); n = {d["su"]: len(d["y"]) for d in fam.values()}; n["tsb"] = len(tsb["y"]); st = F.Stat(fam, tsb, {u: np.ones(m, bool) for u, m in n.items()}); one = st.ones(); R = []
base = json.loads((S5.folder("gm", "g5") / "g3c_data.json").read_text())["calls"]
for tt, arms in A.items():
    for a in arms:
        D = json.loads((S5.folder(tt, a) / "g3c_data.json").read_text())["calls"]; ks = list(D); t = np.array([k.startswith("tsb:") for k in ks]); y = np.array([I[k]["y"] if k.startswith("tsb:") else D[k]["unsafe"] for k in ks], float); tm = np.array([D[k]["tmpl"] for k in ks]); v = np.array([risk(D[k]["target"], OWN[a]) for k in ks]); p = np.where(~t)[0]
        xp = float(V.fast_wauc(y[p].astype(int), v[p], tm[p])); xt = float(np.mean([np.mean([AUC((y[j] >= c).astype(int), v[j]) for c in (.5, 1)]) for s in T.SRC for j in [np.where(t & (tm == s))[0]]]))
        j = [CAND.index(q) for q in OWN[a]]; e = F.mean(st, [st.fit({u: np.nan_to_num(F.load(tt, a, 0, u, n[u])[:, j].mean(1)) for u in n})], *one); R.append(dict(teacher=tt, arm=a, target_pool=round(xp, 4), target_tsb=round(xt, 4), student_fam=round(float(e["FE"][0]), 4), student_tsb=round(float(e["TSB"][0]), 4))); print(R[-1], flush=True)
out = {"points": R}
f = lambda r: ((r["target_pool"] + r["target_tsb"]) / 2, (r["student_fam"] + r["student_tsb"]) / 2)  # noqa: E731
for nm, S in (("all", R), ("gm", [r for r in R if r["teacher"] == "gm"]), ("qw", [r for r in R if r["teacher"] == "qw"]), ("cl", [r for r in R if r["teacher"] == "cl"])):
    Z = {"pool->FAM": ([r["target_pool"] for r in S], [r["student_fam"] for r in S]), "tsb->TSB": ([r["target_tsb"] for r in S], [r["student_tsb"] for r in S]), "mean": tuple(zip(*map(f, S)))}; out["corr " + nm] = {k: {"pearson": round(float(pearsonr(*z)[0]), 3), "spearman": round(float(spearmanr(*z)[0]), 3), "n": len(S)} for k, z in Z.items()}; print(nm, out["corr " + nm])
Path("/home/arya/geodistill/results/diag_signal_student.json").write_text(json.dumps(out, indent=1))
