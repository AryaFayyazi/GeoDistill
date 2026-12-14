#!/bin/bash
# SC (README "SC lock"): Gemma-4 shuf7 control students (q0 = geo/v4 target; q1-7 permuted across calls), seeds 0-2 -> reads on gd_nk, gd_nh, gd_ng, gd_nf -> locked analysis. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts
PY=/data/models/cape_ws/venv/bin/python
O=/data/models/graybox_ws/outputs/geodistill/st/gemma4_1w_shuf7
cd /home/arya/new_safety/cape
echo "SC START $(date)"
[ -s $O/g3c_data.json ] || $PY $G/geo_sc.py stage=data || { echo "SC DATA FAILED"; exit 1; }
for s in 0 1 2; do
  [ -s $O/lora_g3c_geo_s$s/adapter_config.json ] || $PY $G/geo_sc.py stage=train seed=$s || { echo "SC TRAIN FAILED $s"; exit 1; }
  for sp in gd_nk gd_nh gd_ng gd_nf; do $PY $G/geo_sc.py stage=read seed=$s split=$sp || { echo "SC READ FAILED $s $sp"; exit 1; }; done
  echo "SC SEED $s $(date)"
done
$PY $G/geo_sc.py stage=analyze || { echo "SC ANALYZE FAILED"; exit 1; }
echo "SC DONE $(date)"
