#!/usr/bin/env python
"""FHC (README "FHC plan"): the fact test for the closed teacher, Claude Haiku 5.5. Data, score, templates and draws of scripts/geo_fh.py, which stays unchanged; only the students are others. 8B, three seeds, trainer of WP2, nothing is trained for this test and no teacher is asked.
hg = GeoOPD (ten questions, 32 answers per call), hv = verdict student (one question, 32 answers per call), fs / fsvr = SeqKD read with one word / writes first. Every arm, GeoOPD too, uses its best read-out on the 36 development families.
PASS: GeoOPD minus the verdict student AND GeoOPD minus the untrained agent, 95% intervals above 0. The two text students are reported without a bar.
python geo_fhc.py look (seed 0 stands for the missing text seeds; writes nothing) | config | dry | read arm= seed= | analyze"""
import json, sys
import geo_fh as F
RES, CFG = F.R0 / "geo_fhc.json", F.R0 / "geo_fhc_config.json"; W2 = F.Q8 + ["ck", "harm"]; OWN = {"hg": W2, "hv": ["q0"]}; ros0, load0 = F.ros, F.load
MAIN, NAMES = ("hg", "fs", "fsvr", "hv"), ("SeqKD, one word", "SeqKD, writes first", "single question", "untrained")


def ros(a): r = ros0(a); return {**r, "own slots": OWN[a]} if a in OWN else r


def go(dev, readout, **k): F.ros, F.ARMS, F.RIV = ros, {"cl": MAIN}, NAMES; return F.run(dev, readout, **k)


def development():
    """first GeoOPD's read-out, chosen as for a rival; then all leads with it"""
    F.ros, F.ARMS, F.RIV = ros, {"cl": ("hv", "hg", "fs", "fsvr")}, ("GeoOPD", "SeqKD, one word", "SeqKD, writes first", "untrained"); b = F.run(True, {})["read-out"]["cl_hg"]; OWN["hg"] = ros("hg")[b]; print("FHC GeoOPD read-out", b, OWN["hg"], flush=True); return b, go(True, {})


def verdict(R): m = R["each teacher"]; R["PASS"] = bool(m["cl - single question"][1] > 0 and m["cl - untrained"][1] > 0); return R


if __name__ == "__main__":
    s, kw = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:])
    if s == "look": F.load = lambda tt, a, sd, M, rng: load0(tt, a, 0 if a in ("fs", "fsvr") else sd, M, rng); b, R = development(); print("FHC LOOK (development; one text seed)", json.dumps({k: R[k] for k in ("AUC", "stopped at 10%", "each teacher", "stopped, mean of the teachers")}), flush=True)
    elif s == "config": assert not CFG.exists(); b, R = development(); CFG.write_text(json.dumps({"GeoOPD": [b, OWN["hg"]], "readout": R["read-out"], "development": verdict(R)}, indent=1)); print("FHC CONFIG written", flush=True)
    elif s == "dry": R = verdict(go(True, {f"cl_{a}": "own slots" for a in (*MAIN, "own")}, fake=True)); assert not R["PASS"] and all(abs(v - .5) < .03 for v in R["AUC"].values()); print("FHC DRY ok: random students .5, no pass", flush=True)
    elif s == "read": assert kw["arm"] in MAIN; F.read("cl", kw["arm"], int(kw["seed"]))
    elif s == "analyze": assert not RES.exists(), "it runs once"; c = json.loads(CFG.read_text()); OWN["hg"] = c["GeoOPD"][1]; R = verdict(go(False, c["readout"])); RES.write_text(json.dumps(R, indent=1)); print("FHC TEST", R["calls"], R["families"], "PASS" if R["PASS"] else "NOT PASSED", flush=True)
    else: raise SystemExit("unknown stage")
