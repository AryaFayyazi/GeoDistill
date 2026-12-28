"""The comparison of geo_clf_text_seeds_dev.py with GeoOPD at ITS best development read-out too (the verdict question; the rule of the validation table, the same for every student). Development data. -> results/geo_clf_text_s012_best_dev.json"""
import json, geo_fin as F
from pathlib import Path
R = Path("/home/arya/geodistill/results"); c = json.loads((R / "geo_clf_text_s012_dev_config.json").read_text()); c["readout"]["cl_gw"] = "verdict"; assert json.loads((R / "geo_fin_dev.json").read_text())["score"]["cl_gw"]["read-out"] == "verdict"
F.RES = R / "geo_clf_text_s012_best.json"; F.stage_analyze(c, True, False)
