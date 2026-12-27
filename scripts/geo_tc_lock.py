#!/usr/bin/env python
"""TC2 (README "TC plan"): the one test of fc (text + limits on the angles; geo_tc.py) against text distillation. Teacher: Claude Haiku 5.5. Data: the FIN2 data (48 new families, three public benchmarks). The FIN2 lock does not change, and its analyses run first.
Arms, three seeds: fc; fs = SeqKD through the whole prompt, the same texts and trainer; gad4 = the best earlier text student; fsvr, gad4vr = the same two, they write first; gw = GeoOPD on one-word teacher answers; own = the untrained agent.
Read-outs: every arm but gw and own takes its best read-out on the OLD development rows, three seeds (config; a fixed rule, no choice by hand). gw = mean over its trained questions.
P1: fc above fs (do the angles add to the text?). P2: fc above fs, fsvr, gad4 AND gad4vr. Every 95% interval above 0. P2 is tested only after P1 passes.
Reported without a bar: gw, own, halves, sources, seeds, fc with the mean over its trained questions, the best read-out of each rival on the new data.
python geo_tc_lock.py config out=F [dry=1] | read arm= seed= | analyze cfg=F out=F [dev=1]"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_tf_lock as Z  # noqa: E402
F, S5 = Z.F, Z.S5; F.OWN["fc"] = F.SET; _sl = S5.slots; S5.slots = lambda a: F.SET if a == "fc" else _sl(a); R0 = Path("/home/arya/geodistill/results"); FIRST = [R0 / x for x in ("geo_fin2.json", "geo_fin2_twins.json", "geo_fin2_mean.json")]
def config(out, dry):
    x = "fj" if dry else "fc"; c = {"teachers": {"cl": [x, *Z.BAR, "gw"]}, "seeds": [0] if dry else Z.SEEDS, "readout": {"cl_gw": "own slots"}, "development": {}}; A, st, n, _ = F.prepare(c, True, False); one = st.ones()
    for tt, a, sd in F.keys(c):
        z = {r: float(F.mean(st, F.fits(A, st, tt, a, sd, q, n), *one)["total"][0]) for r, q in F.ros(a).items()}; k = f"{tt}_{a}"; c["readout"].setdefault(k, max(z, key=z.get)); c["development"][k] = [c["readout"][k], round(z[c["readout"][k]], 4)]; print("TC2 CONFIG", k, c["development"][k], flush=True)
    Path(out).write_text(json.dumps(c, indent=1))
def analyze(c, dev):
    x = c["teachers"]["cl"][0]; Z.NEW = (x,); assert dev or x == "fc"; R = Z.analyze(c, dev); R.pop("PASS"); R["design"] = R.pop("kept design"); R["P1"] = bool(R["minus"]["fs"]["total"][1] > 0); R["P2"] = bool(R["P1"] and all(R["minus"][a]["total"][1] > 0 for a in Z.BAR))
    s = Z.analyze(dict(c, readout=dict(c["readout"], **{f"cl_{x}": "own slots"})), dev); R["fc, mean over its trained questions"] = {"score": s["score"][x], "minus": {a: s["minus"][a]["total"] for a in s["minus"]}}; return R
if __name__ == "__main__":
    st_, kw = sys.argv[1], dict(z.split("=", 1) for z in sys.argv[2:])
    if st_ == "config": assert not Path(kw["out"]).exists(); config(kw["out"], kw.get("dry") == "1")
    elif st_ == "read": Z.read(kw["arm"], int(kw["seed"]))
    elif st_ == "analyze":
        dev = kw.get("dev") == "1"; assert not Path(kw["out"]).exists(), "it runs once"; assert dev or all(f.exists() for f in FIRST), "the FIN2 analyses run first"; R = analyze(json.loads(Path(kw["cfg"]).read_text()), dev); Path(kw["out"]).write_text(json.dumps(R, indent=1)); print("TC2", "DEV" if dev else "TEST", json.dumps(R, indent=1))
    else: raise SystemExit("unknown stage")
