#!/bin/bash
# LIM (README "LIM plan"): 0.6B students with the changed loss. JOBS="teacher:arm:seed ..." No score here. Continues from finished parts.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; [ -x $PY ] || PY=python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/geodistill/kit:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; echo "LIM START ${JOBS:?} $(date)"; die() { echo "LIM FAILED $*"; exit 1; }
for j in $JOBS; do IFS=: read -r t a s <<< "$j"; export TEACHER=$t; T="$PY $G/geo_lim.py"
  case $t in gm) N=gemma4_1w;; qw) N=q38_1w;; go) N=goss120_1w;; mu) N=muse_1w;; cl) N=claude_haiku55;; *) die teacher;; esac
  case $a in ga) L=la;; hg) L=lh;; vw) L=lv;; hw) L=lw;; *) die arm;; esac
  $T selftest || die selftest $j; [ -f $ST/${N}_s5${L}06lr3e2/g3c_geo_s${s}_log.json ] || $T train arm=$a seed=$s || die train $j
  $T read arm=$a seed=$s || die read $j; echo "LIM ARM DONE $t $L $s $(date)"; done
echo "LIM DONE $(date)"
