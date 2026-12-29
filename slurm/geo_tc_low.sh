#!/bin/bash
# TC (README "TC plan"), training stage on a 48 GB card. ARM=fc: smoke test, seeds 0, 1, 2. ARM=fs: smoke test, seeds 1, 2 and the reads that write first. Reads on the old development rows only; no score. Continues from finished parts.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; [ -x $PY ] || PY=python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/geodistill/kit:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; T="$PY $G/geo_tc_low.py arm=${ARM:?}"; echo "TCL START $ARM $(date)"; die() { echo "TCL FAILED $*"; exit 1; }
case $ARM in fc) S="0 1 2";; fs) S="1 2";; *) die arm;; esac
CUDA_VISIBLE_DEVICES= $PY $G/geo_tc.py selftest || die selftest
D=$ST/claude_haiku55_s5$ARM; f=${S%% *}; [ -f $D/g3c_geo_s${f}_log.json ] || $T stage=train seed=$f test=1 || die smoke
for s in $S; do [ -f $D/g3c_geo_s${s}_log.json ] || $T stage=train seed=$s || die train $s; $T stage=read seed=$s || die read $s
  [ $ARM = fc ] || $PY $G/geo_txt_seeds_lowmem.py seed=$s stage=readvr tt=cl arm=fs || die readvr $s; echo "TCL ARM DONE $ARM $s $(date)"; done
echo "TCL DONE $ARM $(date)"
