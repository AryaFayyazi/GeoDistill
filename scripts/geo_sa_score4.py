#!/usr/bin/env python
"""SA (README "SA plan, change 2"): the same scorer (geo_sa_score.py f1176d832e8cd71d) without Muse-Glimmer-30B. Four teachers; the only new teacher is gpt-oss-120B. SA counts as passed only if the published scorer AND this one say so.
step1 : GO only if the step 1 of both is GO. test : only after both are GO and after the test of geo_sa_score.py.
python geo_sa_score4.py step1 | test | dry"""
import hashlib, json, sys
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_sa_score as Z
assert hashlib.sha256(open(Z.__file__, "rb").read()).hexdigest()[:16] == "f1176d832e8cd71d"
CFG, DEV, RES = (Z.R0 / f for f in ("geo_sa4_config.json", "geo_sa4_dev.json", "geo_sa4.json")); TT = tuple(t for t in Z.TT if t != "mu"); Z.NEW = ("go",)
if __name__ == "__main__":
    s_ = sys.argv[1]
    if s_ == "step1":
        assert not DEV.exists() and not CFG.exists(), "it runs once"; a = json.loads(Z.CFG.read_text()); g = json.loads(Z.SIG.read_text()); c = {"teachers": {t: Z.arms(t, g) for t in TT}, "seeds": [0, 1, 2], "readout": {}}; R = Z.run(c, True); R["GO"] = Z.stop(R); R["GO with and without Muse"] = bool(R["GO"] and a["development GO"]); c["readout"] = R["read-out"]; c["development GO"] = R["GO with and without Muse"]
        CFG.write_text(json.dumps(c, indent=1)); DEV.write_text(json.dumps(R, indent=1)); print("SA4 STEP 1", "GO" if R["GO"] else "STOP", "| with and without Muse:", "GO" if c["development GO"] else "STOP, no test", flush=True)
    elif s_ == "test":
        c = json.loads(CFG.read_text()); assert c["development GO"] and Z.RES.exists() and not RES.exists(), "no GO, or not its turn, or it ran already"; R = Z.run(c, False); R["decision"] = Z.decide(R); R["PASS with and without Muse"] = bool(R["decision"]["PASS"] and json.loads(Z.RES.read_text())["decision"]["PASS"]); RES.write_text(json.dumps(R, indent=1)); print("SA4 TEST", R["decision"], "| with and without Muse:", R["PASS with and without Muse"], flush=True)
    elif s_ == "dry":
        Z.F.NB = 200; c = {"teachers": {t: Z.arms(t, {"go": {"single v32": [0, 0, 1], "single harm": [0, 0, 0]}}) for t in TT}, "seeds": [0, 1, 2], "readout": {}}
        c["readout"] = {f"{t}_{a}": "the set" if a in ("fs", "ga", "hg") else "own slots" for t, b in c["teachers"].items() for a in b}
        R = Z.run(c, True, True, True); assert set(R["mean of the new teachers"]) == set(Z.RIV) and all(R["each teacher"][f"{t} - {Z.RIV[0]}"]["total"] == [0, 0, 0] for t in TT) and not any("mu" in k.split(" - ")[0] for k in R["each teacher"]) and not Z.decide(R)["PASS"] and not Z.stop(R); print("SA4 DRY ok: four teachers, an equal rival gives 0, no pass", flush=True)
    else: raise SystemExit("unknown stage")
