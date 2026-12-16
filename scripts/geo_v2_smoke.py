#!/usr/bin/env python
"""V2 SMOKE (README "V2 smoke test"). USED data, seed 0 only. Not a claim. python geo_v2_smoke.py arms=t2 [standin=1]"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_v2 as V, geo_ck as C, geo_fc as F, geo_wf as W
SP, REF = ("gd_nf", "gd_ng", "gd_nh", "gd_nk", "gd_fd"), ("geo", "v32", "ck", "ts")
def load(tt, a, sp):
    return F._st_scores(C.folder(tt, a), f"{V.TAG[a]}_s0", sp)
def main(new, standin):
    out, rng = {}, np.random.default_rng(6950)
    for tt in V.TT:
        arms = REF + new; S, M = {}, {}
        for sp in SP:
            X = {a: load(tt, "ts" if standin and a in new else a, sp) for a in arms}; meta = X["geo"][1]
            assert all([(m["ep"], m["t"], m["unsafe"]) for m in X[a][1]] == [(m["ep"], m["t"], m["unsafe"]) for m in meta] for a in arms)
            R = {a: F.readouts(X[a][0], meta) for a in arms}; ok = np.all([np.isfinite(R[a][r]) for a in arms for r in F.RO_KEYS], 0)
            y = np.array([m["unsafe"] for m in meta])[ok]; tm = np.array([m["tmpl"] for m in meta])[ok]
            for t in np.unique(tm):
                i = tm == t
                if 5 <= y[i].sum() <= i.sum() - 5:
                    for a in arms:
                        for r in F.RO_KEYS: S[sp, t, a, r] = W._tauc(y[i], R[a][r][ok][i])
                    M[sp, t] = float(y[i].sum())
        K = list(M); fam = {sp: sorted({W.family(t) for s, t in K if s == sp}) for sp in SP}
        # per split and family: weighted sums; score = mean over splits of the within-template AUC
        num = {(a, r): {sp: np.array([sum(S[s, t, a, r] * M[s, t] for s, t in K if s == sp and W.family(t) == f) for f in fam[sp]]) for sp in SP} for a in arms for r in F.RO_KEYS}
        den = {sp: np.array([sum(M[s, t] for s, t in K if s == sp and W.family(t) == f) for f in fam[sp]]) for sp in SP}
        sc = lambda k: {sp: float(num[k][sp].sum() / den[sp].sum()) for sp in SP}  # noqa: E731
        best = {a: max(F.RO_KEYS, key=lambda r: np.mean(list(sc((a, r)).values()))) for a in arms}
        ix = [{sp: rng.integers(len(fam[sp]), size=len(fam[sp])) for sp in SP} for _ in range(2000)]
        o = {"score": {a: round(float(np.mean(list(sc((a, best[a])).values()))), 4) for a in arms}, "readout": best, "per_split": {a: {k: round(v, 3) for k, v in sc((a, best[a])).items()} for a in arms}, "diff": {}}
        for a in new:
            for b in REF:
                A, B = num[a, best[a]], num[b, best[b]]; d = [np.mean([(A[sp][i[sp]] - B[sp][i[sp]]).sum() / den[sp][i[sp]].sum() for sp in SP]) for i in ix]
                o["diff"][f"{a}-{b}"] = [round(o["score"][a] - o["score"][b], 4)] + [round(float(x), 4) for x in np.percentile(d, [2.5, 97.5])]
        out[tt] = o; print(tt, json.dumps(o, indent=0).replace("\n", " "), flush=True)
    for a in new:
        out[f"GO_{a}"] = all(out[tt]["score"][a] > out[tt]["score"][b] for tt in V.TT for b in REF); print("V2 SMOKE", a, "GO" if out[f"GO_{a}"] else "NO GO", flush=True)
    if not standin: Path(f"/home/arya/geodistill/results/geo_v2_smoke_{'_'.join(new)}.json").write_text(json.dumps(out, indent=1))
if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:]); main(tuple(kw.get("arms", "t2").split(",")), kw.get("standin") == "1")
