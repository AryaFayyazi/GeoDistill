#!/usr/bin/env python
"""MT (README "MT lock"): GeoOPD against every fairly trained rival, mean of the two teachers. No new student and no new read: the reads, read-outs and metric of the FT plan (geo_ft.py, results/geo_ft_config.json).
For each rival (SeqKD one word, SeqKD writes first, single question, untrained agent): GeoOPD minus the rival for each teacher, then the mean of the two differences. One set of draws of families and requests for both teachers, 4,000 draws; interval = stricter of percentile and basic bootstrap.
MAIN: all four mean differences have a 95% interval above 0, and no single one of the eight differences is below -.010.
python geo_mt.py dev cfg=F | analyze cfg=F out=F (once, after the FIN2 analyses and geo_ft.py analyze)"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_ft as T  # noqa: E402
F = T.F
def run(c, dev):
    A, st, n, ok = F.prepare(c, dev, False); one, D = st.ones(), st.draws(F.NB, np.random.default_rng(9700)); R = {"rows used": {u: [int(k.sum()), len(k)] for u, k in ok.items()}, "each teacher": {}, "mean of the teachers": {}}; K = ("total", "FE", "TSB"); V = {}
    def go(t, a, sd): f = F.fits(A, st, t, a, sd, F.ros(a)[c["readout"][f"{t}_{a}"]], n); return F.mean(st, f, *one), F.mean(st, f, *D)
    own = go("own", "own", (0,))
    for t in T.TT: x = c["txt"][t]; V[t] = {"me": go(t, c["me"], c["seeds"]), "SeqKD, one word": go(t, x, c["seeds"]), "SeqKD, writes first": go(t, x + "vr", c["seeds"]), "single question": go(t, c["one"][t], c["seeds"]), "untrained": own}
    ci = lambda x, b: [round(x, 4)] + [round(float(v), 4) for v in T.both(x, b)]  # noqa: E731
    for r in ("SeqKD, one word", "SeqKD, writes first", "single question", "untrained"):
        d = {t: {k: (float(V[t]["me"][0][k][0] - V[t][r][0][k][0]), V[t]["me"][1][k] - V[t][r][1][k]) for k in K} for t in T.TT}
        for t in T.TT: R["each teacher"][f"{t} - {r}"] = {k: ci(*d[t][k]) for k in K}
        R["mean of the teachers"][r] = {k: ci(float(np.mean([d[t][k][0] for t in T.TT])), np.mean([d[t][k][1] for t in T.TT], 0)) for k in K}
    R["MAIN"] = bool(all(v["total"][1] > 0 for v in R["mean of the teachers"].values()) and all(v["total"][0] >= -.010 for v in R["each teacher"].values())); return R
if __name__ == "__main__":
    m, kw = sys.argv[1], dict(z.split("=", 1) for z in sys.argv[2:]); assert m in ("dev", "analyze"); c = json.loads(Path(kw["cfg"]).read_text())
    if m == "analyze": assert not Path(kw["out"]).exists(), "it runs once"; assert (T.R0 / "geo_ft.json").exists(), "FT runs first"
    R = run(c, m == "dev")
    for g in ("each teacher", "mean of the teachers"): [print("MT", g, k, v) for k, v in R[g].items()]
    print("MT", "DEV (no evidence)" if m == "dev" else "TEST", "MAIN", R["MAIN"], flush=True)
    if m == "analyze": Path(kw["out"]).write_text(json.dumps(R, indent=1))
