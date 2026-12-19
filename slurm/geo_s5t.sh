#!/bin/bash
# S5T (README "S5R plan"): students of the pooled three-question number (t3), seeds 0, 1, 2, both teachers. One GPU. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; echo "S5T START $(date)"; tn() { case $1 in gm) echo gemma4_1w;; qw) echo q38_1w;; esac; }; T="$PY $G/geo_s5t.py"
[ -f $ST/q38_1w_s5t3/g3c_data.json ] || $T stage=data || { echo "S5T DATA FAILED"; exit 1; }
for s in ${SEEDS:-0 1 2}; do for tt in gm qw; do
  [ -f $ST/$(tn $tt)_s5t3/g3c_geo_s${s}_log.json ] || $T stage=train tt=$tt seed=$s || { echo "S5T TRAIN FAILED $tt $s"; exit 1; }
  $T stage=read tt=$tt seed=$s || { echo "S5T READ FAILED $tt $s"; exit 1; }
  echo "S5T ARM DONE $tt $s $(date)"; done; done
$T stage=analyze seeds=$(echo ${SEEDS:-0 1 2} | tr ' ' ,) || { echo "S5T ANALYZE FAILED"; exit 1; }
echo "S5T DONE $(date)"
