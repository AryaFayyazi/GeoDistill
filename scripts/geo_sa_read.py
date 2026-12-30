#!/usr/bin/env python
"""SA (README "SA plan"): the reads of the 0.6B students on the FIN2 data. Only after step 1 is GO. The reader of geo_fin2.py and of FT, unchanged; no score here.
TEACHER=gm|qw|go|mu|cl python geo_sa_read.py read arm= seed= | readvr seed= | own | check"""
import json, sys
from pathlib import Path
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_sa as A, geo_fin2 as F  # noqa: E401,E402
S5, Q = A.S5, A.Q; assert F.S5 is S5; CFG = Path("/home/arya/geodistill/results/geo_sa_config.json")
def readvr(seed): S5.tsb_items = F.fin_items; S5.suite_items = lambda su: F.fe()[0] if su == "fg" else [("", "", "tsb:" + x["tid"], 0, x["name"], x["args"]) for x in F.fin_items()]; S5.SUITES = ("fg", "ext"); I = {"tsb:" + x["tid"]: x for x in F.fin_items()}; assert len(I) == F.N_EXT; Q.Z.I.clear(); Q.Z.I.update(I); A.W2.readvr(A.TT, seed)
if __name__ == "__main__":
    s_, kw = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:])
    if s_ == "check": print("SA READ CHECK", A.TE, [str(S5.rfile(A.TT, a, 1, "fg")) for a in (*A.ARMS, "fsvr")], S5.rfile("own", "own", 0, "ext")); raise SystemExit
    assert json.loads(CFG.read_text())["development GO"], "step 1 is not GO"
    if s_ == "own": F.stage_read("own", "own", 0)
    elif s_ == "read": assert kw["arm"] in A.ARMS; F.stage_read(A.TT, kw["arm"], int(kw["seed"]))
    elif s_ == "readvr": readvr(int(kw["seed"]))
    else: raise SystemExit("unknown stage")
