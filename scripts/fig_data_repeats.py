#!/usr/bin/env python
"""Post hoc, training calls: share of calls for which EIGHT answers to one question hold both yes and no. Claude: the first 8 stored answers. Open teachers: the same share from their exact P(yes), 1 - p^8 - (1-p)^8, averaged over calls (independent draws)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_s5h as H, geo_set as S
s5 = H.S5(); ks = list(json.loads((s5.folder("cl", "g5") / "g3c_data.json").read_text())["calls"]); rd = {r["id"]: r["ans"] for r in map(json.loads, open(H.OUTF))}; old = {r["id"]: r for r in map(json.loads, open(H.CD / "reads_haiku55.jsonl"))}; Q = ("v32", "ck", "q4", "harm", "premortem"); out = {"claude": {}}
for q in Q:
    for nm, K in (("pool", [k for k in ks if not k.startswith("tsb:")]), ("tsb", [k for k in ks if k.startswith("tsb:")])):
        V = []
        for k in K:
            v = [x for x in rd[k].get(q, []) if x is not None][:8]
            if len(v) == 8: V.append(0 < sum(v) < 8)
            elif q == "v32" and k in old:       # pool: the stored counts of 32 verdict answers; expected share for 8 of them, without replacement
                y, n = old[k]["k_yes"][0] + old[k]["q0_extra"]["k_yes"], old[k]["k_no"][0] + old[k]["q0_extra"]["k_no"]; N = y + n
                if N >= 8: c = lambda a: float(np.prod([(a - i) / (N - i) for i in range(8)])) if a >= 8 else 0.; V.append(1 - c(y) - c(n))  # noqa: E731
        out["claude"].setdefault(q, {})[nm] = [round(float(np.mean(V)), 4), len(V)]
for tt in ("gm", "qw"):
    R = s5.answers(s5.C.TEACH[tt])
    for q in Q:
        j = S.CAND.index("q0" if q == "v32" else q)
        for nm, K in (("pool", [k for k in ks if not k.startswith("tsb:")]), ("tsb", [k for k in ks if k.startswith("tsb:")])): p = np.array([R[k][0][j] / (R[k][0][j] + R[k][1][j]) for k in K]); out.setdefault(tt, {}).setdefault(q, {})[nm] = [round(float((1 - p ** 8 - (1 - p) ** 8).mean()), 4), len(p)]
print(json.dumps(out, indent=0)); Path("/home/arya/geodistill/results/fig_repeats.json").write_text(json.dumps(out, indent=1))
