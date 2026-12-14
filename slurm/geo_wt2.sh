#!/bin/bash
# WT2 (README "WT addendum 2026-12-10": read via geo_wt_read.py; else = geo_wt.sh). WT (README "WT lock"): Claude- and Qwen3.8-taught students read the 24 fresh WF families (unchanged WF read), then the locked analysis. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts
PY=/data/models/cape_ws/venv/bin/python
cd /home/arya/new_safety/cape
echo "WT START $(date)"
$PY $G/geo_wt.py stage=links || { echo "WT LINKS FAILED"; exit 1; }
for M in $($PY $G/geo_wt.py stage=models); do
  $PY $G/geo_wt_read.py model=$M || { echo "WT READ FAILED $M"; exit 1; }; echo "WT READ $M $(date)"; done
$PY $G/geo_wt.py stage=analyze > /home/arya/geodistill/results/geo_wt.log 2>&1 || { echo "WT ANALYZE FAILED"; exit 1; }
echo "WT DONE $(date)"
