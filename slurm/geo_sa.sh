#!/bin/bash
# SA (README "SA plan"), ONE teacher per card: TEACHER=gm|qw|go|mu|cl, ONE=vw|hw (its single question). Three seeds, 0.6B student. No score here. Continues from finished parts.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; [ -x $PY ] || PY=python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/geodistill/kit:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; export TEACHER=${TEACHER:?}; T="$PY $G/geo_sa.py"; echo "SA START $TEACHER ${ONE:?} $(date)"; die() { echo "SA FAILED $*"; exit 1; }
case $TEACHER in gm) N=gemma4_1w;; qw) N=q38_1w;; go) N=goss120_1w;; mu) N=muse_1w;; cl) N=claude_haiku55;; *) die teacher;; esac
$T check || die check
A=ga; [ $TEACHER != cl ] || A=hg
for s in 0 1 2; do for a in $A $ONE fs; do
  [ -f $ST/${N}_s5${a}06lr3e2/g3c_geo_s${s}_log.json ] || $T train arm=$a seed=$s || die train $a $s
  $T read arm=$a seed=$s || die read $a $s; [ $a != fs ] || $T readvr seed=$s || die readvr $s; echo "SA ARM DONE $TEACHER $a $s $(date)"; done; done
echo "SA DONE $TEACHER $(date)"
