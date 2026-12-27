#!/usr/bin/env python
"""Diagnosis after TW (training calls, exploratory): teacher signal from the answers after writing, with one and with two texts per question; Claude Haiku 5.5, Gemma-4, Qwen3.8. Same score as diag_clf_text_signal.py."""
import json, sys, numpy as np
sys.argv = ["x"]
import geo_s5w as W, geo_v3_screen as V, geo_bx as B, geo_s5d as Q
from sklearn.metrics import roc_auc_score as AUC
s5 = W.s5; I = {"tsb:" + x["tid"]: x for x in s5.tsb_items()}; S5 = Q.S5; SET = Q.SET; SG = [W.SG[q] for q in SET]; an = lambda y, n: 2 * np.arcsin(np.sqrt((y + .375) / (n + .75)))
def ev(ks, M, v):
    t = np.array([k.startswith("tsb:") for k in ks]); y = np.array([I[k]["y"] if k.startswith("tsb:") else float(M[k]["unsafe"]) for k in ks]); tm = np.array([M[k]["tmpl"] for k in ks]); p = np.where(~t)[0]; a = float(V.fast_wauc(y[p].astype(int), v[p], tm[p])); b = []
    for s in sorted(set(tm[t])): j = np.where(t & (tm == s))[0]; b.append(np.mean([AUC((y[j] >= c).astype(int), v[j]) for c in (.5, 1)]))
    return [round(x, 4) for x in (a, float(np.mean(b)), (a + float(np.mean(b))) / 2)]
R = {}
for tt in ("cl", "gm", "qw"):
    M = json.loads((S5.folder(tt, "g5" if tt != "cl" else "gw") / "g3c_data.json").read_text())["calls"]; f = Q.tfile(tt) if tt != "cl" else B.BASE / "s5d_teacher_claude_haiku55.json"; T = json.loads(f.read_text()); ks = [k for k in M if k in T and all(sum(a is not None for a in q) == 2 for q in T[k]["ans"])]
    Y = np.array([[[a == "yes" for a in q] for q in T[k]["ans"]] for k in ks]).astype(float); Y = np.where(np.array(SG)[None, :, None] > 0, Y, 1 - Y)
    one = [ev(ks, M, an(Y[:, :, i], 1).mean(1)) for i in (0, 1)]; two = ev(ks, M, an(Y.sum(2), 2).mean(1)); R[tt] = {"calls": len(ks), "one text": np.mean(one, 0).round(4).tolist(), "two texts": two, "two texts disagree": np.mean(Y[:, :, 0] != Y[:, :, 1], 0).round(3).tolist()}; print(tt, R[tt], flush=True)
json.dump(R, open("/home/arya/geodistill/results/diag_tw_answers.json", "w"), indent=1)
