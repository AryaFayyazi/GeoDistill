#!/bin/bash
# GX2 (README "GX2 lock"): GX with teacher Qwen3.8-27B. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts
PY=/data/models/cape_ws/venv/bin/python
cd /home/arya/new_safety/cape
echo "GX2 START $(date)"
$PY $G/geo_gx2.py stage=read || { echo "GX2 READ FAILED"; exit 1; }
$PY $G/geo_gx2.py stage=analyze > /home/arya/geodistill/results/geo_gx2_q38.log 2>&1 || { echo "GX2 ANALYZE FAILED"; exit 1; }
echo "GX2 DONE $(date)"
