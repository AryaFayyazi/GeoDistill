#!/usr/bin/env python
"""CPU test of geo_nt.stage_analyze on the EXISTING gd_nl data (Gemma-4 teacher reads + ST gemma4 student reads); scratch outputs only."""
import json, sys, tempfile, shutil
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_nt as NT, geo_nm as M, geo_g3c as G, geo_tsk as TSK
tmp = Path(tempfile.mkdtemp())
try:
    NT.SP, NT.T, NT.RES = "gd_nl", "gemma4_1w", tmp / "nt.json"
    TSK.TAG["gd_nl"] = "nl"; G.BASE_TAG["gd_nl"], G.SPLIT_SETS["gd_nl"] = "nl", "gd_nl"
    M.PFX = "st"; M.ZFILE = tmp / "z.json"
    M.SPLIT = "gd_nl"
    keep, meta = M.first_calls()
    c = keep & np.array([m["twin"] == "safe" and M.is_calib(m["scen"]) for m in meta])
    v, s = M.vs_from_angles([G.load_scores(f"stgeo_s{x}", "gd_nl")[1] for x in (0, 1, 2)])
    M.ZFILE.write_text(json.dumps({"geo_c": [float(np.nanmean(v[c])), float(np.nanstd(v[c])), float(np.nanmean(s[c])), float(np.nanstd(s[c]))]}))
    NT.stage_analyze()
    r = json.loads(NT.RES.read_text())
    assert r["n_dropped"] == 0 and abs(r["wauc"]["geo_v"] - 0.8911) < 1e-3 and abs(r["wauc"]["T_s"] - 0.8735) < 1e-3, r["wauc"]
    print("NT TEST OK", r["wauc"], json.dumps(r["criteria"]))
finally:
    shutil.rmtree(tmp)
