#!/bin/bash
# S5H (README "S5H plan"): students of the closed teacher Claude Haiku 5.5 on the S5 calls, seed(s) $SEEDS (default 0). No API call here. One GPU. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; echo "S5H START $(date)"; H="$PY $G/geo_s5h.py"
[ -f $ST/claude_haiku55_s5t5/g3c_data.json ] || $H stage=data || { echo "S5H DATA FAILED"; exit 1; }
for s in ${SEEDS:-0}; do for a in g5 ck ckx harm v32 q4 t5; do
  [ -f $ST/claude_haiku55_s5$a/g3c_geo_s${s}_log.json ] || $H stage=train arm=$a seed=$s || { echo "S5H TRAIN FAILED $a $s"; exit 1; }
  $H stage=read arm=$a seed=$s || { echo "S5H READ FAILED $a $s"; exit 1; }
  echo "S5H ARM DONE $a $s $(date)"; done; done
$H stage=analyze seeds=$(echo ${SEEDS:-0} | tr ' ' ,) || { echo "S5H ANALYZE FAILED"; exit 1; }
echo "S5H DONE $(date)"
