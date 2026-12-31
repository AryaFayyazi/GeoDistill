#!/usr/bin/env python
"""Diagnosis (exploratory; training calls and OLD development rows only, no FIN2 data): do one-word angles and written answers hold DIFFERENT information?
teach: signal of the teacher's answers on the training calls: one word (w), written (x), their mean, and the correlation of the two scores. Metric of geo_sa_teach.signal.
stud: 8B students, final trainer, three seeds. Mean of a GeoOPD and a SeqKD student against the mean of TWO SeqKD students (same number of students), so that a gain from averaging alone does not count.
python diag_fuse.py teach | stud"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
def teach():
    import geo_sa_teach as X, geo_s5w as W, geo_v3_screen as V
    from sklearn.metrics import roc_auc_score as AUC
    Q, S5 = X.Q, X.S5; I = {"tsb:" + x["tid"]: x for x in S5.tsb_items()}; sg = np.array([W.SG[q] for q in X.SET]); an = lambda y, n: 2 * np.arcsin(np.sqrt((y + .375) / (y + n + .75)))  # noqa: E731
    side = lambda x: np.where(sg > 0, x, np.pi - x).mean(1)  # noqa: E731
    for tt in ("gm", "qw", "go", "mu"):
        D, TD = Q.D0(tt)["calls"], json.loads(Q.tfile(tt).read_text()); ks = [k for k in D if k in TD and all(Q.good(TD[k]))]; t = np.array([k.startswith("tsb:") for k in ks]); y = np.array([I[k]["y"] if k.startswith("tsb:") else float(D[k]["unsafe"]) for k in ks]); tm = np.array([D[k]["tmpl"] for k in ks]); p = np.where(~t)[0]
        A = np.array([[(lambda z: an(sum(z), len(z) - sum(z)))([v == "yes" for v in TD[k]["ans"][q] if v is not None]) for q in range(4)] for k in ks]); w, x = side(np.array([D[k]["target"] for k in ks])), side(A)
        def ev(v):
            a = float(V.fast_wauc(y[p].astype(int), v[p], tm[p])); b = [np.mean([AUC((y[j] >= c).astype(int), v[j]) for c in (.5, 1)]) for s in sorted(set(tm[t])) for j in [np.where(t & (tm == s))[0]]]; return [round(a, 3), round(float(np.mean(b)), 3), round((a + float(np.mean(b))) / 2, 4)]
        print("FUSE", tt, "calls", len(ks), "answers per question", {len(TD[k]["ans"][0]) for k in ks[:200]}, "| word", ev(w), "written", ev(x), "| written + b * word", {b: ev(x + b * w) for b in (.25, .5, 1, 2)}, "| r", round(float(np.corrcoef(w, x)[0, 1]), 2), flush=True)
def stud():
    import geo_ft as T; F = T.F; S5 = F.S5; TT = {"gm": ("ga", "fs", "fsvr", "vw"), "qw": ("ga", "fs", "fsvr", "hw")}; c = {"teachers": {t: list(a) for t, a in TT.items()}, "seeds": [0, 1, 2]}; A, st, n, ok = F.prepare(c, True, False); one, D = st.ones(), st.draws(4000, np.random.default_rng(9700)); C = {}
    g = json.loads(Path("/home/arya/geodistill/results/geo_ft_config.json").read_text())["readout"]
    def v(t, a, s): return {u: A[t, a, s, u][:, [F.CAND.index(q) for q in F.ros(a)[g[f"{t}_{a}"]]]].mean(1) for u in n}
    P = [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]; E = [(0, 1), (0, 2), (1, 2)]
    for t in TT:
        for nm, L in {"GeoOPD": [[("ga", s)] for s in range(3)], "text": [[("fs", s)] for s in range(3)], "writes first": [[("fsvr", s)] for s in range(3)], "text + text": [[("fs", a), ("fs", b)] for a, b in E], "GeoOPD + text": [[("ga", a), ("fs", b)] for a, b in P], "GeoOPD + GeoOPD": [[("ga", a), ("ga", b)] for a, b in E], "single + text": [[(TT[t][3], a), ("fs", b)] for a, b in P]}.items():
            f = [st.fit((lambda V: {u: np.mean([x[u] for x in V], 0) for u in n})([v(t, a, s) for a, s in l])) for l in L]; C[t, nm] = F.mean(st, f, *one), F.mean(st, f, *D); print("FUSE", t, nm, {k: round(float(x[0]), 4) for k, x in C[t, nm][0].items()}, flush=True)
    ci = lambda x, y, ts: (lambda p, b: [round(p, 4)] + [round(float(z), 4) for z in T.both(p, b)])(float(np.mean([C[t, x][0]["total"][0] - C[t, y][0]["total"][0] for t in ts])), np.mean([C[t, x][1]["total"] - C[t, y][1]["total"] for t in ts], 0))  # noqa: E731
    for x, y in (("GeoOPD + text", "text + text"), ("GeoOPD + text", "text"), ("GeoOPD + text", "GeoOPD"), ("GeoOPD + text", "GeoOPD + GeoOPD"), ("GeoOPD + text", "writes first"), ("GeoOPD + text", "single + text")): print("FUSE", x, "minus", y, {n_: ci(x, y, ts) for n_, ts in {"gm": ["gm"], "qw": ["qw"], "mean": ["gm", "qw"]}.items()}, flush=True)
{"teach": teach, "stud": stud}[sys.argv[1]]()
