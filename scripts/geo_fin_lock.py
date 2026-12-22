# Final test, lock wrapper (README "FIN lock"). geo_fin.py, geo_fin_twins.py and geo_fin_weights.py are NOT edited. It adds three things:
#  (1) a written-read-out ("vr") arm may also use "the set" and "three" (its file holds those questions; the equal read-out rule gives them to every other arm);
#  (2) the Holm step over teachers that the FIN design asks for: p of a teacher = its LARGEST one-sided bootstrap p over all non-pooled rivals and the untrained agent; Holm at one-sided .025;
#  (3) the secondary report (README, S5D result): the same rule without the arms that write text at test time. It has its own Holm step and does not replace the primary.
# usage: geo_fin_lock.py config teachers=gm,qw,cl arms=../../.. seeds=0,1,2 out=F | analyze cfg=F out=F [dev=1] | run <script.py> [args]
import json, runpy, sys
from pathlib import Path
import numpy as np
import geo_fin as F
_ros = F.ros
def ros(arm):
    r = _ros(arm)
    return {**r, "the set": F.SET, "three": F.THREE} if arm.endswith("vr") else r
F.ros = ros
POOLED = ("t5", "t3")
def holm(p, a=.025):
    """p: teacher -> p. Step-down; stops at the first failure."""
    go, o = True, {}
    for i, t in enumerate(sorted(p, key=p.get)): go &= p[t] <= a / (len(p) - i); o[t] = bool(go)
    return o
def pvals(cfg, dev):
    """the same draws as geo_fin.stage_analyze (rng 9700); returns p and the point estimate and interval of every comparison"""
    A, st, n, _ = F.prepare(cfg, dev, False); one, D = st.ones(), st.draws(F.NB, np.random.default_rng(9700)); P, B, o = {}, {}, {}
    for tt, a, sd in F.keys(cfg):
        nm = f"{tt}_{a}"; ft = F.fits(A, st, tt, a, sd, F.ros(a)[cfg["readout"][nm]], n); P[nm], B[nm] = (F.mean(st, ft, *x)["total"] for x in (one, D))
    for tt, arms in cfg["teachers"].items():
        g = next(a for a in arms if F.method(a)); o[tt] = {}
        for nm in [f"{tt}_{a}" for a in arms if not F.method(a) and a not in POOLED] + ["own_own"]:
            d = B[f"{tt}_{g}"] - B[nm]; o[tt][nm] = {"diff": round(float(P[f"{tt}_{g}"][0] - P[nm][0]), 4), "ci": [round(float(q), 4) for q in np.percentile(d, [2.5, 97.5])], "p": float((1 + (d <= 0).sum()) / (len(d) + 1))}
    return o
def report(o):
    R = {}
    for name, keep in (("primary: every rival", lambda nm: True), ("secondary: rivals that write no text at test time", lambda nm: not nm.endswith("vr"))):
        k = {t: {nm: v for nm, v in z.items() if keep(nm)} for t, z in o.items()}; p = {t: max(v["p"] for v in z.values()) for t, z in k.items()}; ci = {t: all(v["ci"][0] > 0 for v in z.values()) for t, z in k.items()}; h = holm(p)
        R[name] = {t: {"p": round(p[t], 5), "worst": max(k[t], key=lambda nm: k[t][nm]["p"]), "all intervals above 0": ci[t], "Holm": h[t], "PASS": bool(ci[t] and h[t])} for t in o}
    return R
if __name__ == "__main__":
    st_ = sys.argv[1]
    if st_ == "run": s = sys.argv[2]; sys.argv = sys.argv[2:]; runpy.run_path(s, run_name="__main__"); raise SystemExit
    kw = dict(x.split("=", 1) for x in sys.argv[2:])
    if st_ == "config":
        import geo_eqro as E
        T = kw["teachers"].split(","); AR = [a.split(",") for a in kw["arms"].split("/")]; assert len(T) == len(AR); F.stage_config(T, AR, [int(s) for s in kw["seeds"].split(",")], "three", kw["out"]); c = E.apply(F, kw["out"])
        for t, a in zip(T, AR): assert "g5" not in a or c["readout"][f"{t}_g5"] == "three", t      # GO_R
        print("FIN LOCK CONFIG", json.dumps(c["readout"]))
    elif st_ == "analyze":
        dev, cfg = kw.get("dev") == "1", json.loads(Path(kw["cfg"]).read_text())
        if dev: F.RES = Path(kw["out"].replace(".json", "_base.json"))      # never touch the published development file
        F.stage_analyze(cfg, dev, False); o = pvals(cfg, dev)
        M = json.loads((Path(str(F.RES).replace(".json", "_dev.json")) if dev else F.RES).read_text())["diff"]      # the two analyses must agree
        for t, z in o.items():
            g = next(a for a in cfg["teachers"][t] if F.method(a))
            for nm, v in z.items(): assert np.allclose(M[f"{t}_{g} - {nm}"]["total"], [v["diff"], *v["ci"]], atol=1.01e-4), (t, nm)
        R = {"comparisons": o, **report(o)}; Path(kw["out"]).write_text(json.dumps(R, indent=1)); print("FIN LOCK", "DEV" if dev else "TEST", json.dumps({k: v for k, v in R.items() if k != "comparisons"}, indent=1))
    else: raise SystemExit("unknown stage " + st_)
