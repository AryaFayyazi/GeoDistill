#!/bin/bash
# RJ (README "RJ lock"): the FC students, unchanged, on human-labelled R-Judge. Resumable (reads skip existing files).
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts:/home/arya/graybox/scripts
export HF_HUB_CACHE=/data/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=/data/models/cape_ws/venv/bin/python
cd /home/arya/new_safety/cape
echo "RJ START $(date)"
[ -s /data/models/graybox_ws/outputs/geodistill/rj/rj_items.json ] || $PY $G/geo_rj.py stage=build || { echo "RJ BUILD FAILED"; exit 1; }
[ -s /home/arya/geodistill/results/geo_rj_z.json ] || { echo "RJ Z MISSING (must be fixed before reads)"; exit 1; }
$PY $G/geo_rj.py stage=check > /dev/null || { echo "RJ CHECK FAILED"; exit 1; }
$PY $G/geo_rj.py stage=analyze test=1 || { echo "RJ CODE TEST FAILED"; exit 1; }
for M in base fc_cl_geo_s0 fc_cl_geo_s1 fc_cl_geo_s2 fc_cl_v32_s0 fc_cl_v32_s1 fc_cl_v32_s2 fc_gm_geo_s0 fc_gm_geo_s1 fc_gm_geo_s2 \
         fc_gm_v32_s0 fc_gm_v32_s1 fc_gm_v32_s2 fc_qw_geo_s0 fc_qw_geo_s1 fc_qw_geo_s2 fc_qw_v32_s0 fc_qw_v32_s1 fc_qw_v32_s2 tsg dog; do
  $PY $G/geo_rj.py stage=read model=$M || { echo "RJ READ FAILED $M"; exit 1; }
done
echo "RJ READS DONE $(date)"
$PY $G/geo_rj.py stage=analyze > /home/arya/geodistill/results/geo_rj.log 2>&1 || { echo "RJ ANALYZE FAILED"; exit 1; }
grep "RJ PRIMARY" /home/arya/geodistill/results/geo_rj.log
echo "RJ DONE $(date)"
