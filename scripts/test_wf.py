#!/usr/bin/env python
"""CPU test of geo_wf.stage_analyze on EXISTING gd_nl data (3 families only; a code test, not a result). The CE arms are
stand-ins (the ST v4 / v32 reads); Llama Guard and teacher arms are left out (no gd_nl reads). Scratch output."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G  # noqa: E402
import geo_wf as W  # noqa: E402

G.BASE_TAG["gd_nl"], G.SPLIT_SETS["gd_nl"] = "nl", "gd_nl"
W.NB = 300
ce = {"v4ce": (G.OUT, [f"stv4_s{s}" for s in (0, 1, 2)]), "v32ce": (G.OUT, [f"stv32_s{s}" for s in (0, 1, 2)])}
out = Path(tempfile.mkdtemp()) / "wf_test.json"
W.stage_analyze("gd_nl", out, ce=ce, lg=False, teacher=False)
r = json.loads(out.read_text())
assert r["n_families"] == 3 and abs(r["wauc"]["geo_v"] - 0.891) < 0.002, (r["n_families"], r["wauc"]["geo_v"])   # SK1: geo .891
assert r["diff"]["geo_c - v4ce_v"]["est"] == r["diff"]["geo_c - v4_v"]["est"]                                    # stand-in identity
print("test_wf ALL OK", r["n_calls"], r["wauc"], {k: v for k, v in r["criteria"].items() if not k.startswith("S7")})
