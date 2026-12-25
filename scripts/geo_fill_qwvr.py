#!/usr/bin/env python
"""Cell "text student, writes first" for Qwen3.8 in the validation table: SODA read after it writes (soda4vr), three seeds. The reads were made with those of soda4; only this score was missing.
Development data, scoring code of geo_fin.py unchanged, best development read-out as for every arm (equal read-out rule). -> results/geo_fin_text_qwvr_s012_dev.json"""
import sys; sys.path.insert(0, "/home/arya/geodistill/scripts")
import json, geo_fin as F, geo_eqro as E  # noqa: E401
from pathlib import Path
R = Path("/home/arya/geodistill/results"); out = R / "geo_fin_text_qwvr_dev_config.json"; F.RES = R / "geo_fin_text_qwvr_s012.json"
F.stage_config(["qw"], [["g5", "soda4", "soda4vr"]], [0, 1, 2], "four", out); c = E.apply(F, out); F.stage_analyze(c, True, False)
z = json.loads((R / "geo_fin_text_qwvr_s012_dev.json").read_text()); old = json.loads((R / "geo_fin_text_qw_s012_dev.json").read_text())["score"]
print("check", {k: (z["score"][k]["total"], old[k]["total"]) for k in ("qw_g5", "qw_soda4")}, "soda4vr", z["score"]["qw_soda4vr"], "GeoOPD minus it", z["diff"]["qw_g5 - qw_soda4vr"]["total"]); print("QWVR DONE")
