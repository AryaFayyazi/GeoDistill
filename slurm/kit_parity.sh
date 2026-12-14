#!/bin/bash
# Kit parity (README "Kit"): kit/verdictgate.py Student scores vs stored research reads on 300 gd_nk calls. Not a method test.
set -uo pipefail
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts
PY=/data/models/cape_ws/venv/bin/python
cd /home/arya/new_safety/cape
$PY /home/arya/geodistill/scripts/kit_parity.py stage=scores || { echo "KIT PARITY FAILED"; exit 1; }
