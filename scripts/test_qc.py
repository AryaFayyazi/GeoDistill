#!/usr/bin/env python
"""CPU test of geo_qc.py on EXISTING gd_nl data with the gemma4 ST students (prefix st): scores, analysis, criteria. Scratch output."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_nm as M  # noqa: E402
import geo_g3c as G  # noqa: E402
import geo_qc as Q  # noqa: E402

M.SPLIT = "gd_nl"
G.BASE_TAG["gd_nl"], G.SPLIT_SETS["gd_nl"] = "nl", "gd_nl"
out = Path(tempfile.mkdtemp()) / "qc_test.json"
Q.stage_analyze(pfx="st", res_path=out)
import json  # noqa: E402
r = json.loads(out.read_text())
assert r["n_calls"] > 1000 and len(r["criteria"]) == 6
print("test_qc ALL OK", r["n_calls"], r["n_dropped"], r["criteria"])
