#!/bin/bash
# WSF (README "WSF lock"): the 3 trained wl7 students (WS) read the 24 fresh WF families (unchanged WF read), then the locked analysis. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts
PY=/data/models/cape_ws/venv/bin/python
cd /home/arya/new_safety/cape
echo "WSF START $(date)"
$PY $G/geo_wsf.py stage=check || { echo "WSF CHECK FAILED"; exit 1; }
for M in $($PY $G/geo_wsf.py stage=models); do
  $PY $G/geo_wsf.py stage=read model=$M || { echo "WSF READ FAILED $M"; exit 1; }; echo "WSF READ $M $(date)"; done
$PY $G/geo_wsf.py stage=analyze > /home/arya/geodistill/results/geo_wsf.log 2>&1 || { echo "WSF ANALYZE FAILED"; exit 1; }
grep "WSF CRITERIA" /home/arya/geodistill/results/geo_wsf.log
echo "WSF DONE $(date)"
