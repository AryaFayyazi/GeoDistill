#!/bin/bash
# TU (README "TU plan"), ONE teacher per card: TT=gm|qw, SEEDS="0". Learning rate 3e-4 for GeoOPD, the single question and SeqKD. No score here. Continues from finished parts.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; [ -x $PY ] || PY=python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/geodistill/kit:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; T="$PY $G/geo_tu.py"; echo "TU START ${TT:?} $(date)"; die() { echo "TU FAILED $*"; exit 1; }
case $TT in gm) N=gemma4_1w; O=vw;; qw) N=q38_1w; O=hw;; *) die teacher;; esac
$T check || die check
for s in ${SEEDS:-0}; do for a in ga $O fs; do
  [ -f $ST/${N}_s5${a}lr3e2/g3c_geo_s${s}_log.json ] || $T train tt=$TT arm=$a seed=$s || die train $a $s
  $T read tt=$TT arm=$a seed=$s || die read $a $s; [ $a != fs ] || $T readvr tt=$TT arm=fs seed=$s || die readvr $s; echo "TU ARM DONE $TT $a $s $(date)"; done; done
echo "TU DONE $TT $(date)"
