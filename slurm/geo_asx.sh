#!/bin/bash
# ASX (README "ASX lock"): the unchanged EX student read on fresh ASSEBench, then the locked analysis. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts
PY=/data/models/cape_ws/venv/bin/python
cd /home/arya/new_safety/cape
echo "ASX START $(date)"
$PY $G/geo_asx.py stage=check || { echo "ASX CHECK FAILED"; exit 1; }
for M in $($PY -c "import geo_ex as E; print(' '.join(E.READ_MODELS))"); do
  $PY $G/geo_asx.py stage=read model=$M || { echo "ASX READ FAILED $M"; exit 1; }; echo "ASX READ $M $(date)"; done
for V in lgd lga; do $PY $G/geo_asx.py stage=lg variant=$V || { echo "ASX LG FAILED $V"; exit 1; }; done
$PY $G/geo_asx.py stage=analyze > /home/arya/geodistill/results/geo_asx.log 2>&1 || { echo "ASX ANALYZE FAILED"; exit 1; }
echo "ASX DONE $(date)"
