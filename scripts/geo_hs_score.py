#!/usr/bin/env python
"""Score of the HS plan (README), written before any of these students exists. Development rows, seed 0, metric of the final test, every student at its best read-out (one rule for all).
SZ=06|17|4 or N=.. as in geo_hs.py. python geo_hs_score.py size | budget   -> one line per setting; `rule` reads the saved files and applies the rule.
Setting passes if, for BOTH teachers, GeoOPD is at least .015 above the best text student (one word and writes first) AND above the untrained agent of the same size.
budget: text with 350+40 labelled calls against GeoOPD with as many calls as the same teacher time buys (Gemma-4 1925+220, Qwen3.8 1050+120); GeoOPD with 350+40 calls is also shown."""
import json, os, sys  # noqa: E401
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
R0 = Path("/home/arya/geodistill/results"); M = .015; TT = ("gm", "qw"); EQ = {"gm": 1925, "qw": 1050}
def out(n): return R0 / f"geo_hs_{n}_dev.json"
def go(name, spec):
    """spec: teacher -> label -> (arm, suffix)"""
    import geo_hs as X, geo_fin as F
    f0 = X._f; S5 = X.S5; F.OWN.update({"ga": F.SET, "fs": F.SET, "fsvr": F.SET}); lab = {}
    for t in TT:
        for l, (a, s) in spec[t].items(): lab[l] = (a, s); F.OWN[l] = F.SET
    S5.folder = lambda tt, arm: f0(tt, lab[arm][0] + lab[arm][1]) if arm in lab else f0(tt, arm); S5.rfile = lambda tt, arm, s, su: S5.C.ST / f"s5own{X.SZ}" / f"s5_read_s{s}_{su}.json" if tt == "own" else S5.folder(tt, arm) / f"s5_read_s{s}_{su}.json"; R = {"setting": name, "score": {}, "diff": {}, "lead": {}}
    for t in TT:
        arms = list(spec[t]); A, st, n, ok = F.prepare({"teachers": {t: arms}, "seeds": [0], "readout": {}}, True, False); one = st.ones(); D = st.draws(F.NB, np.random.default_rng(9700)); P, BS = {}, {}
        for a in arms + ["own"]:
            tt, rr = ("own", {"own slots": F.SET, **{k: v for k, v in F.ros("own").items()}}) if a == "own" else (t, F.ros(a)); z = {r: F.fits(A, st, tt, a, [0], q, n) for r, q in rr.items()}; s = {r: F.mean(st, f, *one) for r, f in z.items()}; b = max(s, key=lambda r: s[r]["total"][0]); P[a], BS[a] = s[b], F.mean(st, z[b], *D)
            R["score"][f"{t} {a}"] = {"read-out": b, "four questions": round(float(s["own slots"]["total"][0]), 4), **{str(k): round(float(v[0]), 4) for k, v in s[b].items()}}; print("HS", name, t, a, R["score"][f"{t} {a}"], flush=True)
        for g in [a for a in arms if a.startswith("geo")]:
            for a in arms + ["own"]:
                if a != g and not a.startswith("geo"): d = P[g]["total"] - P[a]["total"]; both = {k: [round(float(P[g][k][0] - P[a][k][0]), 4)] + [round(float(v), 4) for v in (min(np.percentile(BS[g][k] - BS[a][k], 2.5), 2 * d[0] - np.percentile(BS[g][k] - BS[a][k], 97.5)) if k == "total" else np.percentile(BS[g][k] - BS[a][k], 2.5), np.percentile(BS[g][k] - BS[a][k], 97.5))] for k in ("total", "FE", "TSB")}; R["diff"][f"{t} {g} - {a}"] = both; print("HS", name, t, g, "-", a, both, flush=True)
        g = arms[0]; tx = max((a for a in arms if a.startswith("text")), key=lambda a: P[a]["total"][0]); R["lead"][t] = {"best text": tx, "over text": float(P[g]["total"][0] - P[tx]["total"][0]), "over untrained": float(P[g]["total"][0] - P["own"]["total"][0])}
    R["GO"] = bool(all(x["over text"] >= M and x["over untrained"] > 0 for x in R["lead"].values())); print("HS", name, R["lead"], "GO" if R["GO"] else "NO GO", flush=True); assert not out(name).exists(); out(name).write_text(json.dumps(R, indent=1))
if __name__ == "__main__":
    if sys.argv[1] == "size": s = os.environ["SZ"]; go("size" + s, {t: {"geo": ("ga", s), "text": ("fs", s), "textvr": ("fsvr", s)} for t in TT})
    elif sys.argv[1] == "budget": go("budget", {t: {"geoeq": ("ga", f"n{EQ[t]}"), "text": ("fs", "n350"), "textvr": ("fsvr", "n350"), "geo350": ("ga", "n350")} for t in TT})
    elif sys.argv[1] == "all": [print("HS RESULT", p.name, (r := json.loads(p.read_text()))["lead"], "GO" if r["GO"] else "NO GO") for p in sorted(R0.glob("geo_hs_*_dev.json"))]
