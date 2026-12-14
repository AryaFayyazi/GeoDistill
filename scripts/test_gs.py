#!/usr/bin/env python
"""CPU code test of geo_gs.analyze on EXISTING gd_nl data (3 families; a code test, not a result). CE arms are stand-ins (the ST
v4 / v32 reads); no Llama Guard or teacher reads exist on gd_nl. Scratch output. Checks: the stand-in identity, and that geo_s
residuals match the dev study (posthoc_readout_dev.py) at every burden."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G  # noqa: E402
import geo_gs as S  # noqa: E402

G.BASE_TAG["gd_nl"], G.SPLIT_SETS["gd_nl"] = "nl", "gd_nl"
ce = {"v4ce": (G.OUT, [f"stv4_s{s}" for s in (0, 1, 2)]), "v32ce": (G.OUT, [f"stv32_s{s}" for s in (0, 1, 2)])}
out = Path(tempfile.mkdtemp()) / "gs_test.json"
r = S.analyze("gd_nl", out, ce=ce, lg=False, teacher=False, nb=300)
assert r["n_families"] == 3, r["n_families"]
assert r["U"]["v4ce_v"] == r["U"]["v4_v"] and r["U"]["v32ce_s"] == r["U"]["v32_s"], "stand-in identity"
dev = json.loads(Path("/home/arya/geodistill/results/posthoc_readout_dev.json").read_text())["gd_nl"]
for B in S.BS:
    a, b = r["resid"][f"geo_s|{B}"], dev["geo_s"][f"resid{B}"]
    assert abs(a - b) < 0.003, (B, a, b)
print("test_gs ALL OK", json.dumps({"best": r["best_readout_of_baseline"], "U_diff": r["U_diff"], "P1": r["criteria"]}, default=str)[:1500])
