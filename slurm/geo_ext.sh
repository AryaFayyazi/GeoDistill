#!/bin/bash
# EXT (README "EXT"): exact teacher reads on the two seen outside benchmarks. One GPU. Resumable (200-call chunks).
set -uo pipefail
G=/home/arya/geodistill/scripts; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; echo "EXT START $(date)"
for J in "gemma4_1w a" "q38_1w a"; do set -- $J; $PY $G/geo_ext.py stage=read teacher=$1 part=$2 || { echo "EXT READ FAILED $J"; exit 1; }; echo "EXT READ DONE $J $(date)"; done
$PY $G/geo_ext.py stage=analyze || { echo "EXT ANALYZE FAILED"; exit 1; }
$PY $G/geo_ext.py stage=read teacher=gemma4_1w part=b || { echo "EXT READ FAILED gemma4_1w b"; exit 1; }
echo "EXT DONE $(date)"
