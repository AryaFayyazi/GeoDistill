#!/bin/bash
# AXD (README "AXD"): diagnostic raw-text read of Qwen3.8 on 400 sampled calls; no labels used.
set -uo pipefail
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts
PY=/data/models/cape_ws/venv/bin/python
cd /home/arya/new_safety/cape
$PY /home/arya/geodistill/scripts/geo_axd.py stage=check || { echo "AXD CHECK FAILED"; exit 1; }
$PY /home/arya/geodistill/scripts/geo_axd.py stage=read || { echo "AXD READ FAILED"; exit 1; }
echo "AXD DONE $(date)"
