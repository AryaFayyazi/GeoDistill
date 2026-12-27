#!/usr/bin/env python
"""Diagnosis after the TW result (development rows, seed 0): every read-out of every arm, split into families and public rows. Exploratory; it decides nothing."""
import json, numpy as np
import geo_tw as T
F = T.F
arms = ["wa", "wb", "gw"] + list(T.TEXT)
A, st, n, ok = F.prepare({"teachers": {"cl": arms}, "seeds": [0], "readout": {}}, True, False); one = st.ones(); R = {}
for a in arms:
    for r, q in F.ros(a).items():
        m = {k: round(float(v[0]), 4) for k, v in F.mean(st, F.fits(A, st, "cl", a, [0], q, n), *one).items()}; R.setdefault(a, {})[r] = m
        print(f"{a:9s} {r:14s} {str(q)[:60]:60s} " + " ".join(f"{str(k)[:9]} {v:.3f}" for k, v in m.items()), flush=True)
json.dump(R, open("/home/arya/geodistill/results/diag_tw_questions.json", "w"), indent=1)
