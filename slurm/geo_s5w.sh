#!/bin/bash
# S5W (README "S5W plan"): seed 0 of gw (the chosen design); only if GO: seeds 1 and 2 of gw and of the five S5H rivals, then the analysis on seeds 1,2 alone. No API call. One GPU. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; echo "S5W START $(date)"; H="$PY $G/geo_s5h.py"; X="$PY $G/geo_s5w.py"; RES=/home/arya/geodistill/results/geo_s5w
new() { [ -f $ST/claude_haiku55_s5gw/g3c_geo_s$1_log.json ] || $X train seed=$1 || { echo "S5W TRAIN FAILED gw $1"; exit 1; }; $X read seed=$1 || { echo "S5W READ FAILED gw $1"; exit 1; }; echo "S5W ARM DONE gw $1 $(date)"; }
old() { [ -f $ST/claude_haiku55_s5$1/g3c_geo_s$2_log.json ] || $H stage=train arm=$1 seed=$2 || { echo "S5W TRAIN FAILED $1 $2"; exit 1; }; $H stage=read arm=$1 seed=$2 || { echo "S5W READ FAILED $1 $2"; exit 1; }; echo "S5W ARM DONE $1 $2 $(date)"; }
[ -f $ST/claude_haiku55_s5gw/g3c_data.json ] || { $X screen && $X data; } || { echo "S5W DATA FAILED"; exit 1; }
new 0; $X analyze seeds=0 || { echo "S5W ANALYZE FAILED"; exit 1; }
if [ "$($PY -c "import json;print(json.load(open('${RES}_s0.json'))['GO'])")" = True ]; then
  echo "S5W SEED 0 GO, seeds 1 and 2 start"; for s in 1 2; do new $s; for a in ck ckx harm v32 q4; do old $a $s; done; done
  $X analyze seeds=1,2 || { echo "S5W ANALYZE FAILED"; exit 1; }
fi
echo "S5W DONE $(date)"
