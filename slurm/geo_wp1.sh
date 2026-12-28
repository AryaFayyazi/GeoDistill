#!/bin/bash
# WP (README "WP plan"), seed 0, ONE teacher per card: TT=gm|qw. The commands of geo_wp.sh, with the smoke tests for this teacher. No score here. Continues from finished parts.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; [ -x $PY ] || PY=python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/geodistill/kit:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; T="$PY $G/geo_wp.py"; echo "WP START ${TT:?} $(date)"; die() { echo "WP FAILED $*"; exit 1; }
case $TT in gm) N=gemma4_1w;; qw) N=q38_1w;; *) die teacher;; esac
for a in ga fs; do
  [ -f $ST/${N}_s5$a/g3c_geo_s0_log.json ] || [ -f $ST/${N}_s5$a/g3c_geo_s0_test_log.json ] || $T train tt=$TT arm=$a seed=0 test=1 || die smoke $a
  [ -f $ST/${N}_s5$a/g3c_geo_s0_log.json ] || $T train tt=$TT arm=$a seed=0 || die train $a
  $T read tt=$TT arm=$a seed=0 || die read $a; [ $a = ga ] || $T readvr tt=$TT arm=fs || die readvr; echo "WP ARM DONE $TT $a $(date)"
done
echo "WP DONE $TT $(date)"
