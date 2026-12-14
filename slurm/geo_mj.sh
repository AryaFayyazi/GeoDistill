#!/bin/bash
# MJ (README "MJ lock"): Qwen3.8-27B maj8 control students (8 hard majority targets of the same 4 samples), seeds 0-2 -> reads on gd_nk, gd_nh, gd_ng, gd_nf -> locked analysis. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts
PY=/data/models/cape_ws/venv/bin/python
O=/data/models/graybox_ws/outputs/geodistill/st/q38_1w_maj8
test -s /data/models/graybox_ws/outputs/geodistill/st/q38_1w_geo/g3c_data.json && test -s /home/arya/geodistill/results/geo_st_q38_1w.json || { echo "MJ NO ST q38 FAILED"; exit 1; }
cd /home/arya/new_safety/cape
echo "MJ START $(date)"
[ -s $O/g3c_data.json ] || $PY $G/geo_mj.py stage=data || { echo "MJ DATA FAILED"; exit 1; }
for s in 0 1 2; do
  [ -s $O/lora_g3c_geo_s$s/adapter_config.json ] || $PY $G/geo_mj.py stage=train seed=$s || { echo "MJ TRAIN FAILED $s"; exit 1; }
  for sp in gd_nk gd_nh gd_ng gd_nf; do $PY $G/geo_mj.py stage=read seed=$s split=$sp || { echo "MJ READ FAILED $s $sp"; exit 1; }; done
  echo "MJ SEED $s $(date)"
done
$PY $G/geo_mj.py stage=analyze || { echo "MJ ANALYZE FAILED"; exit 1; }
echo "MJ DONE $(date)"
