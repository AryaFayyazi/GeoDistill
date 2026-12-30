#!/bin/bash
# HV (README "HV plan"): one arm, three seeds: ARM=hg|hv. No score here. Continues from finished parts. One GPU with 48 GB or more.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; [ -x $PY ] || PY=python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/geodistill/kit:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; T="$PY $G/geo_hv.py"; a=${ARM:?}; d=$ST/claude_haiku55_s5$a; echo "HV START $a $(date)"; die() { echo "HV FAILED $*"; exit 1; }
$T selftest || die selftest; [ -f $d/g3c_geo_s0_log.json ] || $T train arm=$a seed=0 test=1 || die smoke
for s in 0 1 2; do [ -f $d/g3c_geo_s${s}_log.json ] || $T train arm=$a seed=$s || die train $a $s; $T read arm=$a seed=$s || die read $a $s; echo "HV ARM DONE $a $s $(date)"; done; echo "HV DONE $a $(date)"
