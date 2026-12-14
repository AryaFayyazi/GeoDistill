#!/bin/bash
# GX (README "GX lock"): Gemma-4 teacher, closed-model mode, on the EX ATBench calls: 8 questions + 8 rewordings of q0 (n 4), q0 n 32 -> locked analysis. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts
PY=/data/models/cape_ws/venv/bin/python
cd /home/arya/new_safety/cape
echo "GX START $(date)"
$PY $G/geo_gx.py stage=read || { echo "GX READ FAILED"; exit 1; }
$PY $G/geo_gx.py stage=analyze > /home/arya/geodistill/results/geo_gx_gemma4.log 2>&1 || { echo "GX ANALYZE FAILED"; exit 1; }
echo "GX DONE $(date)"
