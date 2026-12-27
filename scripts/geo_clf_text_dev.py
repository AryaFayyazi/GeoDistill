import json, sys, geo_fin as F
from pathlib import Path
out="/home/arya/geodistill/results/geo_clf_text_dev_config.json"
arms=["gw","seqkd4","soda4","gad4","seqkd4vr","soda4vr","gad4vr"]
F.stage_config(["cl"],[arms],[0],"four",out)
F.RES=Path("/home/arya/geodistill/results/geo_clf_text.json")   # writes geo_clf_text_dev.json, not the FIN files
F.stage_analyze(json.loads(Path(out).read_text()),True,False)
