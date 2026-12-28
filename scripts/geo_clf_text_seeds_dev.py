"""Three seeds of the text student of Claude Haiku 5.5 that the published rule selected (GAD), development data (README "CLF plan"). Same code and rule as geo_clf_text_dev.py; only the seeds change. -> results/geo_clf_text_s012_dev.json"""
import json, geo_fin as F
from pathlib import Path
R = Path("/home/arya/geodistill/results"); out = R / "geo_clf_text_s012_dev_config.json"; assert not out.exists()
F.stage_config(["cl"], [["gw", "gad4", "gad4vr"]], [0, 1, 2], "four", str(out))
F.RES = R / "geo_clf_text_s012.json"   # writes geo_clf_text_s012_dev.json, not the FIN files
F.stage_analyze(json.loads(out.read_text()), True, False)
