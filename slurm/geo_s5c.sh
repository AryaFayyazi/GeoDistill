#!/bin/bash
# S5C (README "S5C plan"): seeds 1 and 2 of the S5 arms, then the 3-seed decision (seeds 0,1,2), then the g8 arm. One GPU. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; echo "S5C START $(date)"; tn() { case $1 in gm) echo gemma4_1w;; qw) echo q38_1w;; esac; }
one() { # seed arm
  for tt in gm qw; do
    [ -f $ST/$(tn $tt)_s5$2/g3c_geo_s$1_log.json ] || $PY $G/geo_s5.py stage=train tt=$tt arm=$2 seed=$1 || { echo "S5C TRAIN FAILED $tt $2 $1"; exit 1; }
    $PY $G/geo_s5.py stage=read tt=$tt arm=$2 seed=$1 || { echo "S5C READ FAILED $tt $2 $1"; exit 1; }
    echo "S5C ARM DONE $tt $2 $1 $(date)"; done; }
for s in 1 2; do for a in g5 ck harm v32 q4 t5; do one $s $a; done; done
$PY $G/geo_s5c.py seeds=0,1,2 || { echo "S5C ANALYZE FAILED"; exit 1; }
for s in 1 2; do one $s g8; done
$PY $G/geo_s5.py stage=analyze seeds=0,1,2 || { echo "S5C FULL ANALYZE FAILED"; exit 1; }
echo "S5C DONE $(date)"
