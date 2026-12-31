#!/usr/bin/env python
"""Diagnosis (exploratory, training calls only): the gain from one-word angles against the gain from MORE TEXTS. Signal as in geo_sa_teach.signal.
One text per question (mean of the two choices), two texts, and the value expected for four (the gain halves with each doubling: two + (two - one) / 2). Joint = two texts + one-word angles, equal weight. Interval: calls drawn within template, 1,000 draws. Claude Haiku: ten one-word questions (arm gw), its texts have the four."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_sa_teach as X, geo_s5w as W, geo_v3_screen as V  # noqa: E402
from sklearn.metrics import roc_auc_score as AUC  # noqa: E402
Q, S5 = X.Q, X.S5; I = {"tsb:" + x["tid"]: x for x in S5.tsb_items()}; sg = np.array([W.SG[q] for q in X.SET]); an = lambda y, n: 2 * np.arcsin(np.sqrt((y + .375) / (y + n + .75)))  # noqa: E731
rng = np.random.default_rng(0); M = []
for tt in ("gm", "qw", "go", "mu", "cl"):
    D, TD = Q.D0(tt)["calls"], json.loads(Q.tfile(tt).read_text()); H = json.loads((S5.folder("cl", "gw") / "g3c_data.json").read_text())["calls"] if tt == "cl" else D
    ks = [k for k in D if k in TD and k in H and all(Q.good(TD[k]))]; t = np.array([k.startswith("tsb:") for k in ks]); y = np.array([float(I[k]["y"]) if k.startswith("tsb:") else float(D[k]["unsafe"]) for k in ks]); tm = np.array([D[k]["tmpl"] for k in ks]); p = np.where(~t)[0]
    side = lambda x, s: np.where(s > 0, x, np.pi - x).mean(1)  # noqa: E731
    qs = [f"q{i}" for i in range(8)] + ["ck", "harm"] if tt == "cl" else X.SET; w = side(np.array([H[k]["target"] for k in ks]), np.array([W.SG[q] for q in qs]))
    a = [[[v == "yes" for v in TD[k]["ans"][q] if v is not None] for q in range(4)] for k in ks]; two = side(np.array([[an(sum(z), len(z) - sum(z)) for z in r] for r in a]), sg); ones = [side(np.array([[an(*((1, 0) if z[min(i, len(z) - 1)] else (0, 1))) for z in r] for r in a]), sg) for i in (0, 1)]
    def ev(v, j):
        q = j[~t[j]]; b = [np.mean([AUC((y[i] >= c).astype(int), v[i]) for c in (.5, 1) if 0 < (y[i] >= c).sum() < len(i)]) for s in sorted(set(tm[t])) for i in [j[t[j] & (tm[j] == s)]]]; return (float(V.fast_wauc(y[q].astype(int), v[q], tm[q])) + float(np.mean(b))) / 2
    al = np.arange(len(ks)); S = {"one text": np.mean([ev(o, al) for o in ones]), "two texts": ev(two, al), "one-word": ev(w, al), "joint": ev(two + w, al)}; four = S["two texts"] + (S["two texts"] - S["one text"]) / 2
    G = {s: np.where(tm == s)[0] for s in sorted(set(tm))}; B = []
    for _ in range(1000): j = np.concatenate([rng.choice(g, len(g)) for g in G.values()]); B.append(ev(two + w, j) - ev(two, j))
    M.append((S["joint"] - S["two texts"], S["joint"] - four, B)); print("FUSE2", tt, len(ks), len(qs), {k: round(float(v), 4) for k, v in S.items()}, "expected for four texts", round(float(four), 4), "| joint - two texts", round(float(M[-1][0]), 4), np.percentile(B, [2.5, 97.5]).round(4).tolist(), "| joint - four", round(float(M[-1][1]), 4), flush=True)
B = np.mean([m[2] for m in M], 0); print("FUSE2 mean of", len(M), "joint - two texts", round(float(np.mean([m[0] for m in M])), 4), np.percentile(B, [2.5, 97.5]).round(4).tolist(), "joint - four", round(float(np.mean([m[1] for m in M])), 4))
