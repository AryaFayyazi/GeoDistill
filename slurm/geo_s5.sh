#!/bin/bash
# S5 (README "S5 plan"): students of the small question set and its rivals, seed(s) $SEEDS (default 0). One GPU. Resumable: finished parts are skipped.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; echo "S5 START $(date)"; tn() { case $1 in gm) echo gemma4_1w;; qw) echo q38_1w;; esac; }
[ -f $ST/q38_1w_s5g8/g3c_data.json ] || $PY $G/geo_s5.py stage=data || { echo "S5 DATA FAILED"; exit 1; }
[ -d $ST/gemma4_1w_s5g5/lora_g3c_geo_s0 ] || $PY $G/geo_s5.py stage=train tt=gm arm=g5 seed=0 test=1 || { echo "S5 SMOKE FAILED"; exit 1; }
$PY $G/geo_s5.py stage=read tt=own || { echo "S5 READ FAILED own"; exit 1; }
for s in ${SEEDS:-0}; do for a in g5 ck harm v32 q4 t5 g8; do for tt in gm qw; do
  [ -f $ST/$(tn $tt)_s5$a/g3c_geo_s${s}_log.json ] || $PY $G/geo_s5.py stage=train tt=$tt arm=$a seed=$s || { echo "S5 TRAIN FAILED $tt $a $s"; exit 1; }
  $PY $G/geo_s5.py stage=read tt=$tt arm=$a seed=$s || { echo "S5 READ FAILED $tt $a $s"; exit 1; }
  echo "S5 ARM DONE $tt $a $s $(date)"; done; done; done
$PY $G/geo_s5.py stage=analyze seeds=$(echo ${SEEDS:-0} | tr ' ' ,) || { echo "S5 ANALYZE FAILED"; exit 1; }
echo "S5 DONE $(date)"
