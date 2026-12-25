"""FIN2, rules (README "FIN2 lock"). The first final test (geo_fin.py) and the development data are used data here; the new data are read only by "analyze".
Read-outs: GeoOPD = the mean over ALL its trained questions. Every rival and the untrained agent = the read-out (geo_fin.ros, plus the two question sets for the arm that writes) with the best mean of its development score and its score in the first final test.
P1, per teacher: GeoOPD above every rival that answers in one word (all arms but the pooled students t5, t3 and the "vr" arm) and above the untrained agent; every 95% interval above 0, and Holm over the three teachers at one-sided .025
   (p of a teacher = its LARGEST one-sided bootstrap p). P2, only Gemma-4: GeoOPD minus GAD that writes first (gad4vr), lower bound above -.015.
Reported without a bar: t5, t3; halves; sources; seeds; the best read-out of each rival on the new data; everything again with the read-outs of the first final test; matched twins.
python geo_fin2_lock.py config out=F | analyze cfg=F out=F [test=1: random numbers] [dev=1: development data]"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_fin as F1, geo_fin2 as F
from geo_fin_lock import holm      # this import also gives geo_fin.ros the two question sets for the writing arm
F.ros = F1.ros; RD = Path("/home/arya/geodistill/results"); OLD = RD / "geo_fin_config.json"; POOLED, MARGIN = ("t5", "t3"), .015
def config(out):
    old = json.loads(OLD.read_text()); Z = {}
    for nm, dev in (("development", True), ("first final test", False)):
        A, st, n, _ = F1.prepare(old, dev, False); one = st.ones()
        for tt, a, sd in F1.keys(old): Z.setdefault(f"{tt}_{a}", {})[nm] = {r: float(F1.mean(st, F1.fits(A, st, tt, a, sd, q, n), *one)["total"][0]) for r, q in F1.ros(a).items()}
    R = {"teachers": old["teachers"], "seeds": old["seeds"], "readout": {}, "why": {}}
    for tt, a, _ in F1.keys(old):
        k = f"{tt}_{a}"; m = {r: (Z[k]["development"][r] + v) / 2 for r, v in Z[k]["first final test"].items()}; b = "own slots" if F1.method(a) else max(m, key=m.get); R["readout"][k] = b; R["why"][k] = {"chosen": b, "mean of the two": round(m[b], 4), "best three": {r: round(m[r], 4) for r in sorted(m, key=m.get, reverse=True)[:3]}}; print(k, R["why"][k], flush=True)
    Path(out).write_text(json.dumps(R, indent=1)); print("FIN2 CONFIG WRITTEN", out)
def run(cfg, dev, test):
    A, st, n, ok = F.prepare(cfg, dev, test); one, D = st.ones(), st.draws(F.NB, np.random.default_rng(9700)); P, B, S = {}, {}, {}; R = {"rows used": {u: [int(k.sum()), len(k)] for u, k in ok.items()}, "families": {s: len(f) for s, f in st.F.items()}, "clusters": {c: len(u[1]) for c, u in st.U.items()}, "score": {}, "GeoOPD minus": {}, "best read-out on these data": {}}
    def go(tt, a, sd, q): ft = F.fits(A, st, tt, a, sd, q, n); return F.mean(st, ft, *one), F.mean(st, ft, *D), [float(st.ev(x, *one)["total"][0]) for x in ft]
    for tt, a, sd in F.keys(cfg): k = f"{tt}_{a}"; P[k], B[k], S[k] = go(tt, a, sd, F.ros(a)[cfg["readout"][k]]); R["score"][k] = {"read-out": cfg["readout"][k], **{x: round(float(v[0]), 4) for x, v in P[k].items()}, "seeds": [round(x, 4) for x in S[k]]}
    def cmp(g, k, p=None, b=None): p, b = (P[k], B[k]) if p is None else (p, b); d = B[g]["total"] - b["total"]; return {**{x: [round(float(P[g][x][0] - p[x][0]), 4)] + [round(float(q), 4) for q in np.percentile(B[g][x] - b[x], [2.5, 97.5])] for x in P[g]}, "p": float((1 + (d <= 0).sum()) / (len(d) + 1))}
    p1, ci = {}, {}
    for tt, arms in cfg["teachers"].items():
        g = next(f"{tt}_{a}" for a in arms if F.method(a)); o = R["GeoOPD minus"][tt] = {}; h = R["best read-out on these data"][tt] = {}
        for k in [f"{tt}_{a}" for a in arms if not F.method(a)] + ["own_own"]:
            a = k.split("_")[1]; o[k] = cmp(g, k); o[k]["seeds"] = [round(x - y, 4) for x, y in zip(S[g], S[k] if a != "own" else S[k] * 3)]; sd = (0,) if a == "own" else cfg["seeds"]; T = k.split("_")[0]
            C = {r: F.mean(st, F.fits(A, st, T, a, sd, q, n), *one)["total"][0] for r, q in F.ros(a).items()}; b = max(C, key=C.get); y = go(T, a, sd, F.ros(a)[b]); h[k] = [b, *cmp(g, k, y[0], y[1])["total"]]
        q = {k: v for k, v in o.items() if k.split("_")[1] not in POOLED and not k.endswith("vr")}; p1[tt] = max(v["p"] for v in q.values()); ci[tt] = all(v["total"][1] > 0 for v in q.values()); R.setdefault("P1", {})[tt] = {"rivals": sorted(q), "largest p": round(p1[tt], 5), "hardest rival": max(q, key=lambda k: q[k]["p"]), "all intervals above 0": ci[tt]}
    hm = holm(p1)
    for t in p1: R["P1"][t]["PASS"] = bool(ci[t] and hm[t])
    v = R["GeoOPD minus"]["gm"]["gm_gad4vr"]["total"]; R["P2"] = {"difference": v, "margin": -MARGIN, "PASS": bool(v[1] > -MARGIN)}; return R
if __name__ == "__main__":
    st_, kw = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:])
    if st_ == "config": assert not Path(kw["out"]).exists(); config(kw["out"])
    elif st_ == "analyze":
        cfg = json.loads(Path(kw["cfg"]).read_text()); dev, test = kw.get("dev") == "1", kw.get("test") == "1"; assert not Path(kw["out"]).exists(), "it runs once"; R = run(cfg, dev, test); old = json.loads(OLD.read_text())["readout"]
        R["with the read-outs of the first final test"] = {k: v for k, v in run({**cfg, "readout": old}, dev, test).items() if k in ("score", "GeoOPD minus")}; Path(kw["out"]).write_text(json.dumps(R, indent=1)); print("FIN2", "DEV" if dev else "RANDOM NUMBERS" if test else "TEST", json.dumps({k: R[k] for k in ("rows used", "families", "clusters", "P1", "P2")}, indent=1))
    else: raise SystemExit("unknown stage " + st_)
