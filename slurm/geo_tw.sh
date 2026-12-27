#!/bin/bash
# TW (README "TW plan"): seed 0 of the two designs, then the development score. One GPU. Continues from finished parts.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; T="$PY $G/geo_tw.py"; echo "TW START $(date)"; die() { echo "TW FAILED $*"; exit 1; }
[ -s $ST/claude_haiku55_s5wb/g3c_data.json ] || $T stage=data || die data
for a in wb wa; do [ -f $ST/claude_haiku55_s5$a/g3c_geo_s0_log.json ] || $T stage=train arm=$a seed=0 test=1 || die smoke $a; done
for a in wb wa; do [ -f $ST/claude_haiku55_s5$a/g3c_geo_s0_log.json ] || $T stage=train arm=$a seed=0 || die train $a; $T stage=read arm=$a seed=0 || die read $a; echo "TW ARM DONE $a $(date)"; done
$T stage=score seeds=0 || die score; echo "TW DONE $(date)"
