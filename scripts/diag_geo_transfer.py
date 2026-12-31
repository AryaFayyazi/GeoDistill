#!/usr/bin/env python
"""Diagnosis (exploratory, development rows, no labels used): does the student take over the GEOMETRY of its teacher, also on questions that were never trained?
Rows: the 1,271 public development rows (no student trained on them). Teacher: exact probabilities of the 12 candidate questions. Students 8B, final trainer, three seeds: ga GeoOPD, fs SeqKD (same four questions), vw / hw single question, own = untrained.
Trained: q4, ck, premortem, harm. Held out: q0-q3, q5-q7, safe.
map  = Spearman correlation of all pairwise distances between calls (angles of the question group) of student and teacher (the agreement of GreyBox). each = mean Spearman of single questions over rows. err = mean absolute angle error (radians)."""
import json, sys
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_s5 as S5
from scipy.stats import rankdata
from scipy.spatial.distance import pdist
CAND = list(S5.S.CAND); TR = ["q4", "ck", "premortem", "harm"]; HO = [q for q in CAND if q not in TR]; TN = {"gm": "gemma4_1w", "qw": "q38_1w"}; I, _, va = S5.tsb_split(); keys = ["tsb:" + I[i]["tid"] for i in va]
ang = lambda P: 2 * np.arcsin(np.sqrt(np.clip(P[:, 0] / np.maximum(P.sum(1), 1e-12), 0, 1)))  # noqa: E731
rho = lambda a, b: float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])  # noqa: E731
def student(tt, a, s):
    f = S5.folder(tt, a) / f"s5_read_s{s}_tsb.json"; return ang(np.array(json.loads(f.read_text()), float))
def measure(S, T):
    r = {}
    for nm, qs in (("trained", TR), ("held out", HO), ("all", CAND)):
        j = [CAND.index(q) for q in qs]; r[nm] = {"map": rho(pdist(S[:, j]), pdist(T[:, j])), "each": float(np.mean([rho(S[:, i], T[:, i]) for i in j])), "err": float(np.abs(S[:, j] - T[:, j]).mean())}
    return r
if __name__ == "__main__":
    print("rows", len(keys), flush=True)
    for tt in ("gm", "qw"):
        A = S5.answers(TN[tt]); T = ang(np.array([A[k] for k in keys], float)); out = {}
        for a in ("own", "ga", "fs", "vw", "hw"):
            try: out[a] = [measure(student(tt, a, s), T) for s in (0, 1, 2)] if a != "own" else [measure(student("own", "own", 0), T)]
            except (FileNotFoundError, KeyError) as e: print(tt, a, "missing", repr(e)[:160]); continue
            print(tt, a, {g: {m: [round(float(np.mean([x[g][m] for x in out[a]])), 3), [round(x[g][m], 3) for x in out[a]]] for m in ("map", "each", "err")} for g in ("trained", "held out")}, flush=True)
