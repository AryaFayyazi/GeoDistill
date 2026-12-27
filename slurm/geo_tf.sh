#!/bin/bash
# TF (README "TF plan"): smoke tests, three students at seed 0, reads, then one score. One GPU. Continues from finished parts.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/geodistill/kit:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; T="$PY $G/geo_tf.py"; echo "TF START $(date)"; die() { echo "TF FAILED $*"; exit 1; }
for a in fj fa fs; do [ -f $ST/claude_haiku55_s5$a/g3c_geo_s0_log.json ] || $T train arm=$a seed=0 test=1 || die smoke $a; done
for a in fj fa fs; do [ -f $ST/claude_haiku55_s5$a/g3c_geo_s0_log.json ] || $T train arm=$a seed=0 || die train $a; $T read arm=$a seed=0 || die read $a; echo "TF ARM DONE $a $(date)"; done
$T readvr arm=fs || die readvr
$T score || die score; echo "TF DONE $(date)"
