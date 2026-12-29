#!/bin/bash
# HS2 step A (README "HS2 plan"), ONE teacher per card: TT=gm|qw, SZ=06|17. Three more training settings for GeoOPD and SeqKD, seed 0. No score here. Continues from finished parts.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; [ -x $PY ] || PY=python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/geodistill/kit:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; export SZ=${SZ:-06}; T="$PY $G/geo_hs2.py"; echo "HS2 START ${TT:?} $SZ $(date)"; die() { echo "HS2 FAILED $*"; exit 1; }
case $TT in gm) N=gemma4_1w;; qw) N=q38_1w;; *) die teacher;; esac
for x in 3e-4:2 1e-4:4 3e-4:4; do export LR=${x%:*} EP=${x#*:}; $T check || die check; for a in ga fs; do d=$ST/${N}_s5$a${SZ}lr${LR%%e*}e$EP
  [ -f $d/g3c_geo_s0_log.json ] || $T train tt=$TT arm=$a seed=0 || die train $d; $T read tt=$TT arm=$a seed=0 || die read $d; [ $a = ga ] || $T readvr tt=$TT arm=fs seed=0 || die readvr $d; echo "HS2 ARM DONE $(basename $d) $(date)"; done; done
echo "HS2 DONE $TT $SZ $(date)"
