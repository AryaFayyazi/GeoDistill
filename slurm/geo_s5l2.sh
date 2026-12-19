#!/bin/bash
# S5L, seeds 1 and 2 of the two logit-distillation baselines (README "S5L plan", GO_L: they enter the final test with 3 seeds). wg5 is descriptive and is not repeated. One GPU. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; echo "S5L2 START $(date)"; tn() { case $1 in gm) echo gemma4_1w;; qw) echo q38_1w;; esac; }
for s in 1 2; do for a in lopdck lopdv; do for tt in gm qw; do
  [ -f $ST/$(tn $tt)_s5$a/g3c_geo_s${s}_log.json ] || $PY $G/geo_s5l.py stage=train tt=$tt arm=$a seed=$s || { echo "S5L2 TRAIN FAILED $tt $a $s"; exit 1; }
  $PY $G/geo_s5l.py stage=read tt=$tt arm=$a seed=$s || { echo "S5L2 READ FAILED $tt $a $s"; exit 1; }
  echo "S5L2 ARM DONE $tt $a $s $(date)"; done; done; done
echo "S5L DONE seeds 1 2 $(date)"
