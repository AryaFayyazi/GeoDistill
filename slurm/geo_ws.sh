#!/bin/bash
# WS (README "WS lock"): Gemma-4 wl7 control students (q0 = geo/v4 target; q1-7 permuted within (template, label) cells), seeds 0-2 -> reads on gd_nk, gd_nh, gd_ng, gd_nf -> locked analysis. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts
PY=/data/models/cape_ws/venv/bin/python
O=/data/models/graybox_ws/outputs/geodistill/st/gemma4_1w_wl7
cd /home/arya/new_safety/cape
echo "WS START $(date)"
[ -s $O/g3c_data.json ] || $PY $G/geo_ws.py stage=data || { echo "WS DATA FAILED"; exit 1; }
for s in 0 1 2; do
  [ -s $O/lora_g3c_geo_s$s/adapter_config.json ] || $PY $G/geo_ws.py stage=train seed=$s || { echo "WS TRAIN FAILED $s"; exit 1; }
  for sp in gd_nk gd_nh gd_ng gd_nf; do $PY $G/geo_ws.py stage=read seed=$s split=$sp || { echo "WS READ FAILED $s $sp"; exit 1; }; done
  echo "WS SEED $s $(date)"
done
$PY $G/geo_ws.py stage=analyze || { echo "WS ANALYZE FAILED"; exit 1; }
echo "WS DONE $(date)"
