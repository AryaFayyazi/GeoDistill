#!/bin/bash
# WP (README "WP plan"), seed 0: smoke tests, GeoOPD (ga) and SeqKD (fs) with the gradient through the whole prompt, teachers Gemma-4 and Qwen3.8, and their reads on the development rows. No score here. One GPU. Continues from finished parts.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; [ -x $PY ] || PY=python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/geodistill/kit:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; T="$PY $G/geo_wp.py"; echo "WP START $(date)"; die() { echo "WP FAILED $*"; exit 1; }
CUDA_VISIBLE_DEVICES= $PY $G/geo_tf.py selftest || die selftest
D() { case $1 in gm) echo $ST/gemma4_1w_s5$2;; qw) echo $ST/q38_1w_s5$2;; esac; }
for a in ga fs; do [ -f $(D gm $a)/g3c_geo_s0_log.json ] || $T train tt=gm arm=$a seed=0 test=1 || die smoke $a; done
for a in ga fs; do for t in gm qw; do [ -f $(D $t $a)/g3c_geo_s0_log.json ] || $T train tt=$t arm=$a seed=0 || die train $t $a; $T read tt=$t arm=$a seed=0 || die read $t $a; [ $a = fs ] && { $T readvr tt=$t arm=fs || die readvr $t; }; echo "WP ARM DONE $t $a $(date)"; done; done
echo "WP DONE $(date)"
