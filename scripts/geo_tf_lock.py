#!/usr/bin/env python
"""TF2: the one test of GeoOPD trained through the whole prompt (teacher: Claude Haiku 5.5, answers after writing) against text distillation, on the data of FIN2. Its code and rule are separate from the FIN2 lock, which does not change. It runs only after a GO of the TF plan.
Arms, three seeds: X = the design kept by the TF plan (fa or fj); fs = SeqKD trained through the whole prompt; gad4 = the best earlier text student; fsvr, gad4vr = the same two, they write first; gw = GeoOPD on one-word teacher answers; own = the untrained agent.
Read-outs: X and gw = mean over their trained questions. The others = best read-out on development data, three seeds (config).
PASS: X above fs, fsvr, gad4 AND gad4vr, every 95% interval above 0 (all must hold, so no correction). Reported without a bar: gw, own, halves, sources, seeds, the best read-out of each rival on the new data.
python geo_tf_lock.py config x=fa|fj out=F | check cfg=F | read cfg=F arm= seed= | analyze cfg=F out=F [dev=1]"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_fin2 as F, geo_cl_txt as W  # noqa: E401  (geo_cl_txt: teacher name)
S5 = F.S5; NEW = ("fa", "fj"); BAR = ("fs", "fsvr", "gad4", "gad4vr"); RIV = BAR; SEEDS = [0, 1, 2]
ALL = NEW + ("fs", "fsvr"); F.OWN.update({a: F.SET for a in ALL}); _sl = S5.slots; S5.slots = lambda a: F.SET if a in ALL else _sl(a)
def config(x, out):
    c = {"teachers": {"cl": [x, *RIV, "gw"]}, "seeds": SEEDS, "readout": {f"cl_{x}": "own slots", "cl_gw": "own slots"}, "development": {}}; A, st, n, _ = F.prepare(c, True, False); one = st.ones()
    for tt, a, sd in F.keys(c):
        z = {r: float(F.mean(st, F.fits(A, st, tt, a, sd, q, n), *one)["total"][0]) for r, q in F.ros(a).items()}; k = f"{tt}_{a}"; c["readout"].setdefault(k, max(z, key=z.get)); c["development"][k] = [c["readout"][k], round(z[c["readout"][k]], 4)]; print("TF2 CONFIG", k, c["development"][k], flush=True)
    Path(out).write_text(json.dumps(c, indent=1))
def read(arm, seed):
    if arm.endswith("vr"): import geo_txt_seeds_fin2 as V; return V.main({"seed": str(seed), "stage": "finalvr", "tt": "cl", "arm": arm[:-2]})
    F.stage_read("cl", arm, seed)
def analyze(c, dev):
    x = c["teachers"]["cl"][0]; assert x in NEW; A, st, n, ok = F.prepare(c, dev, False); one, D = st.ones(), st.draws(F.NB, np.random.default_rng(9700)); P, B, S = {}, {}, {}; R = {"kept design": x, "rows used": {u: [int(k.sum()), len(k)] for u, k in ok.items()}, "score": {}, "minus": {}, "best read-out on these data": {}}
    def go(tt, a, sd, q): f = F.fits(A, st, tt, a, sd, q, n); return F.mean(st, f, *one), F.mean(st, f, *D), [float(st.ev(z, *one)["total"][0]) for z in f]
    def cmp(p, b): return {k: [round(float(P[x][k][0] - p[k][0]), 4)] + [round(float(q), 4) for q in np.percentile(B[x][k] - b[k], [2.5, 97.5])] for k in p}
    for tt, a, sd in F.keys(c): P[a], B[a], S[a] = go(tt, a, sd, F.ros(a)[c["readout"][f"{tt}_{a}"]]); R["score"][a] = {"read-out": c["readout"][f"{tt}_{a}"], **{k: round(float(v[0]), 4) for k, v in P[a].items()}, "seeds": [round(z, 4) for z in S[a]]}
    for tt, a, sd in F.keys(c):
        if a == x: continue
        R["minus"][a] = {**cmp(P[a], B[a]), "seeds": [round(u - v, 4) for u, v in zip(S[x], S[a] * (3 if a == "own" else 1))]}
        C = {r: float(F.mean(st, F.fits(A, st, tt, a, sd, q, n), *one)["total"][0]) for r, q in F.ros(a).items()}; b = max(C, key=C.get); p, bs, _ = go(tt, a, sd, F.ros(a)[b]); R["best read-out on these data"][a] = [b, *cmp(p, bs)["total"]]
    R["PASS"] = bool(all(R["minus"][a]["total"][1] > 0 for a in BAR)); return R
if __name__ == "__main__":
    st_, kw = sys.argv[1], dict(z.split("=", 1) for z in sys.argv[2:])
    if st_ == "config": assert not Path(kw["out"]).exists(); config(kw["x"], kw["out"])
    elif st_ == "check": F.stage_check(json.loads(Path(kw["cfg"]).read_text()))
    elif st_ == "read": read(kw["arm"], int(kw["seed"]))
    elif st_ == "analyze":
        assert not Path(kw["out"]).exists(), "it runs once"; dev = kw.get("dev") == "1"; R = analyze(json.loads(Path(kw["cfg"]).read_text()), dev); Path(kw["out"]).write_text(json.dumps(R, indent=1)); print("TF2", "DEV" if dev else "TEST", json.dumps(R, indent=1))
    else: raise SystemExit("unknown stage")
