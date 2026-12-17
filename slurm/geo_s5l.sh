#!/bin/bash
# S5L (README "S5L plan"): logit OPD baselines (lopdv, lopdck) and white-box GeoOPD (wg5) on the S5 calls, seed(s) $SEEDS (default 0). One GPU. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; echo "S5L START $(date)"; tn() { case $1 in gm) echo gemma4_1w;; qw) echo q38_1w;; esac; }
[ -f $ST/q38_1w_s5wg5/g3c_data.json ] || $PY $G/geo_s5l.py stage=data || { echo "S5L DATA FAILED"; exit 1; }
[ -f $ST/gemma4_1w_s5lopdv/g3c_lopdv_lr1_e4_s0_test_log.json ] || $PY $G/geo_s5l.py stage=train tt=gm arm=lopdv seed=0 test=1 || { echo "S5L SMOKE FAILED"; exit 1; }
for s in ${SEEDS:-0}; do for a in lopdv lopdck wg5; do for tt in gm qw; do
  [ -f $ST/$(tn $tt)_s5$a/g3c_geo_s${s}_log.json ] || $PY $G/geo_s5l.py stage=train tt=$tt arm=$a seed=$s || { echo "S5L TRAIN FAILED $tt $a $s"; exit 1; }
  $PY $G/geo_s5l.py stage=read tt=$tt arm=$a seed=$s || { echo "S5L READ FAILED $tt $a $s"; exit 1; }
  echo "S5L ARM DONE $tt $a $s $(date)"; done; done; done
# the analysis needs every S5 arm of the same seeds
for s in ${SEEDS:-0}; do for a in g5 ck harm v32 q4 t5 g8; do for tt in gm qw; do [ -f $ST/$(tn $tt)_s5$a/s5_read_s${s}_tsb.json ] || { echo "S5L WAITS: S5 $tt $a $s not read; analysis skipped"; echo "S5L DONE (no analysis) $(date)"; exit 0; }; done; done; done
$PY $G/geo_s5l.py stage=analyze seeds=$(echo ${SEEDS:-0} | tr ' ' ,) || { echo "S5L ANALYZE FAILED"; exit 1; }
echo "S5L DONE $(date)"
