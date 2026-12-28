#!/bin/bash
# WP2 (README "WP2 plan"), ONE teacher per card: TT=gm|qw. Seeds 1 and 2 of ga and fs, then the strongest single-question student of this teacher, seeds 0 to 2. No score here. Continues from finished parts.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; [ -x $PY ] || PY=python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/geodistill/kit:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; T="$PY $G/geo_wp2.py"; echo "WP2 START ${TT:?} $(date)"; die() { echo "WP2 FAILED $*"; exit 1; }
case $TT in gm) N=gemma4_1w; O=vw;; qw) N=q38_1w; O=hw;; *) die teacher;; esac
$T selftest || die selftest
for x in ga:1 fs:1 ga:2 fs:2 $O:0 $O:1 $O:2; do a=${x%:*}; s=${x#*:}
  [ -f $ST/${N}_s5$a/g3c_geo_s${s}_log.json ] || $T train tt=$TT arm=$a seed=$s || die train $x
  $T read tt=$TT arm=$a seed=$s || die read $x; [ $a != fs ] || $T readvr tt=$TT arm=fs seed=$s || die readvr $x; echo "WP2 ARM DONE $TT $a $s $(date)"
done
echo "WP2 DONE $TT $(date)"
