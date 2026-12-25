#!/bin/bash
# CLP (README "CLP plan"): pooled-angle students of the two Claude teachers, seeds 0, 1, 2. One GPU. Continues from finished parts.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/graybox/scripts
PY=/data/models/cape_ws/venv/bin/python; [ -x $PY ] || PY=python
cd /home/arya/new_safety/cape; echo "CLP START $(date)"; T="$PY $G/geo_clpool.py"; d() { case $1 in cl) echo claude_haiku55_s5tp;; sn) echo sonnet55_1w_s5tp;; esac; }
$T check || { echo "CLP CHECK FAILED"; exit 1; }
for s in 0 1 2; do for tt in cl sn; do
  [ -f $ST/$(d $tt)/g3c_geo_s${s}_log.json ] || $T train tt=$tt seed=$s || { echo "CLP TRAIN FAILED $tt $s"; exit 1; }
  $T read tt=$tt seed=$s || { echo "CLP READ FAILED $tt $s"; exit 1; }
  echo "CLP ARM DONE $tt $s $(date)"; done; done
echo "CLP DONE $(date)"
