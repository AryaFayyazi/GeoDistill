#!/usr/bin/env python
"""Exploratory, after the FHC result: is the verdict student of Claude Haiku 5.5 low on the fact test only because of its read-out (the question "safe", chosen on the development families)? It is scored at EVERY read-out of the rival search; the best one is picked on the test itself, in favour of the rival. GeoOPD stays at its published read-out. Writes results/diag_fhc_verdict.json."""
import json
import geo_fhc as C
F = C.F; c = json.loads(C.CFG.read_text()); C.OWN["hg"] = c["GeoOPD"][1]; out = {}
for r in C.ros("hv"):
    ro = dict(c["readout"]); ro["cl_hv"] = r; F.ros, F.ARMS, F.RIV = C.ros, {"cl": ("hg", "hv")}, ("single question", "untrained"); R = F.run(False, ro); out[r] = {"AUC": R["AUC"]["cl_hv"], "GeoOPD minus it": R["each teacher"]["cl - single question"], "stopped": R["stopped at 10%"]["cl_hv"], "GeoOPD": R["AUC"]["cl_hg"]}
b = max(out, key=lambda k: out[k]["AUC"]); out["best on the test"] = b; (F.R0 / "diag_fhc_verdict.json").write_text(json.dumps(out, indent=1)); print("DIAG best", b, out[b]); [print("DIAG", k, v) for k, v in out.items() if isinstance(v, dict)]
