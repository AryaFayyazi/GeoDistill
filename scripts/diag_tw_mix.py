#!/usr/bin/env python
"""Diagnosis after TW (development rows, seed 0, exploratory): do the angle student and the text students hold different things? Mean of two students' risk angles, both with one word per question."""
import json, numpy as np
import geo_tw as T
F = T.F; arms = ["wb", "wa", "seqkd4", "gad4", "gw"]; own = [F.CAND.index(q) for q in T.SET]; hm = [F.CAND.index("harm")]
A, st, n, ok = F.prepare({"teachers": {"cl": arms}, "seeds": [0], "readout": {}}, True, False); one = st.ones(); dr = st.draws(2000, np.random.default_rng(9700)); R, BS = {}, {}
v = lambda a, j: {u: A["cl", a, 0, u][:, j].mean(1) for u in n}
avg = lambda *z: {u: np.mean([x[u] for x in z], 0) for u in n}
def show(name, x): f = [st.fit(x)]; R[name] = {str(k): round(float(q[0]), 4) for k, q in F.mean(st, f, *one).items()}; BS[name] = F.mean(st, f, *dr)["total"]; print(f"{name:30s}", R[name], flush=True)
show("gad4 harm", v("gad4", hm)); show("wb own", v("wb", own)); show("gad4 own", v("gad4", own))
for a, b in (("wb", "seqkd4"), ("wb", "gad4"), ("wa", "gad4"), ("seqkd4", "gad4"), ("gw", "gad4")): show(f"{a} + {b}", avg(v(a, own), v(b, own)))
for a in ("wb + gad4", "wb + seqkd4", "wa + gad4"): d = BS[a] - BS["gad4 harm"]; print(a, "- gad4 harm", round(R[a]["total"] - R["gad4 harm"]["total"], 4), np.percentile(d, [2.5, 97.5]).round(4))
json.dump(R, open("/home/arya/geodistill/results/diag_tw_mix.json", "w"), indent=1)
