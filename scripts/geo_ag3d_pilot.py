#!/usr/bin/env python
"""AG3d pilot read-out: the smoke rule of geo_ag3c_pilot.py and the limits of geo_ag3_pilot.py, both unchanged, for one candidate.
python geo_ag3d_pilot.py smoke | pilot"""
import json, sys
sys.path.insert(0, "/home/arya/geodistill/scripts"); import geo_ag3c_pilot as C
A = "ministral_8bf"
if sys.argv[1] == "smoke": raise SystemExit(0 if C.smoke(A) else 1)
z = C.P.one(A, "ag3pilotd"); print("AG3D PILOT", json.dumps(z)); print("AG3D", "PASSED" if z["pass"] else "FAILED")
