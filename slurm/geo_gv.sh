#!/bin/bash
# GV (README "GV lock"): geometry-distilled verdict students (seeds 0-2) -> reads on gd_nf, gd_ng, gd_nh, gd_nk -> analysis. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts
PY=/data/models/cape_ws/venv/bin/python
O=/data/models/graybox_ws/outputs/geodistill/gv
cd /home/arya/new_safety/cape
echo "GV START $(date)"
[ -s $O/g3c_data.json ] || $PY $G/geo_gv.py stage=data || { echo "GV DATA FAILED"; exit 1; }
for s in 0 1 2; do [ -d $O/lora_g3c_verdict_s$s ] || $PY $G/geo_gv.py stage=train seed=$s || { echo "GV TRAIN FAILED $s"; exit 1; }; echo "GV TRAINED $s $(date)"; done
for sp in gd_nk gd_nh gd_ng gd_nf; do for s in 0 1 2; do $PY $G/geo_gv.py stage=read model=verdict_s$s split=$sp || { echo "GV READ FAILED $sp $s"; exit 1; }; done; echo "GV READ $sp $(date)"; done
$PY $G/geo_gv.py stage=analyze || { echo "GV ANALYZE FAILED"; exit 1; }
echo "GV DONE $(date)"
