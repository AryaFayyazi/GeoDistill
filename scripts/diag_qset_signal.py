#!/usr/bin/env python
"""Diagnosis (exploratory, training calls of the pool only, development labels, no student): is the weak signal of the one-word answers of gpt-oss-120B and Muse-Glimmer a matter of WHICH questions we ask?
Pool calls that have all answers. Sets: S5 four; the eight policy questions; eight + checklist + harm (W2); all eleven / twelve. AUC within template (V.fast_wauc), the metric of geo_sa_teach.signal, first half ("own calls"). gm and qw: exact probabilities; go and mu: the eight questions with four sampled answers each (against them), the other questions exact."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_wp2 as W2, geo_s5 as S5, geo_s5w as W, geo_v3_screen as V
import geo_sa_teach as SAT  # noqa: E402,F401  (adds the two new teachers to the name tables)
Q = W2.W.Q; O = Path(S5.G_OUT); D = Q.D0("gm")["calls"]; sg = dict(W.SG); own = [k for k in D if not k.startswith("tsb:")]; ang = lambda y, n: 2 * np.arcsin(np.sqrt(np.clip(y / np.maximum(y + n, 1e-9), 0, 1)))  # noqa: E731
EIGHT = [f"q{i}" for i in range(8)]; SETS = {"S5 four": ["q4", "ck", "premortem", "harm"], "eight": EIGHT, "eight + ck + harm": EIGHT + ["ck", "harm"], "all": EIGHT + ["ck", "premortem", "harm"], "eight + ck": EIGHT + ["ck"], "ck": ["ck"], "q0": ["q0"]}
def load(tt):
    t = {"gm": "gemma4_1w", "qw": "q38_1w", "go": "goss120_1w", "mu": "muse_1w"}[tt]; R = {}
    if tt in ("gm", "qw"):
        A = S5.answers(t); return {k: {q: (A[k][0][i], A[k][1][i]) for i, q in enumerate(S5.S.CAND)} for k in own if k in A}
    s = "s4"; P = {}      # four sampled answers per question, stored as count + 3/8
    for d in ("q8uab", "q8ug"): P.update(json.loads((O / f"teacher_reads_{d}_{t}_{s}.json").read_text()))
    N = json.loads((O / f"sa_word_{t}.json").read_text())
    for k in own:
        if k in P and k in N: R[k] = {**{q: (P[k][0][i], P[k][1][i]) for i, q in enumerate(EIGHT)}, **{q: (N[k][0][i], N[k][1][i]) for i, q in enumerate(["q4", "ck", "premortem", "harm"])}}
    return R
if __name__ == "__main__":
    A = {t: load(t) for t in ("gm", "qw", "go", "mu")}; ks = sorted(set.intersection(*(set(v) for v in A.values()))); y = np.array([int(D[k]["unsafe"]) for k in ks]); tm = np.array([D[k]["tmpl"] for k in ks]); print("calls", {t: len(v) for t, v in A.items()}, "common", len(ks), "unsafe", int(y.sum()), "own calls in the lists", len(own), flush=True); Z = {}
    for t in A:
        r = {q: (lambda a: a if sg[q] > 0 else np.pi - a)(ang(*(np.array([A[t][k][q][j] for k in ks], float) for j in (0, 1)))) for q in SETS["all"]}; Z[t] = r
        TD = json.loads(Q.tfile(t).read_text()); an = lambda z: 2 * np.arcsin(np.sqrt((sum(z) + .375) / (len(z) + .75)))  # noqa: E731
        w = np.array([np.mean([(lambda a: a if sg[q] > 0 else np.pi - a)(an([v == "yes" for v in TD[k]["ans"][i] if v is not None] or [0, 1])) for i, q in enumerate(SETS["S5 four"])]) if k in TD else np.nan for k in ks]); g = ~np.isnan(w)
        f = lambda v: round(float(V.fast_wauc(y[g], v[g], tm[g])), 3)  # noqa: E731
        print(t, "written", f(w), "|", {n: f(np.mean([r[q] for q in qs], 0)) for n, qs in SETS.items()}, "| each", {q: f(r[q]) for q in SETS["all"]}, "| sd", {q: round(float(r[q].std()), 2) for q in SETS["all"]}, flush=True)
