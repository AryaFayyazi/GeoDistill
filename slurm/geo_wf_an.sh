#!/bin/bash
# WF analysis (README "WF lock"): the locked gd_wf analysis + the gd_nm descriptive companion (same code, 3 families).
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts
PY=/data/models/cape_ws/venv/bin/python
cd /home/arya/new_safety/cape
$PY $G/geo_wf.py stage=analyze || { echo "WF ANALYZE FAILED"; exit 1; }
$PY - <<'P' || { echo "WF NM COMPANION FAILED"; exit 1; }
import sys; from pathlib import Path; sys.path.insert(0, "/home/arya/geodistill/scripts"); import geo_wf as W
W.stage_analyze("gd_nm", Path("/home/arya/geodistill/results/geo_wf_gd_nm_companion.json"))
P
echo "WF ANALYSIS DONE $(date)"
