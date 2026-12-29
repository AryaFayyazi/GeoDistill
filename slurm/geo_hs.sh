#!/bin/bash
# HS (README "HS plan"), seed 0: GeoOPD and SeqKD for smaller students (0.6B, 1.7B), then for the 8B student with few labels. Each setting is scored once when its students are read. One GPU. Continues from finished parts.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/geodistill/kit:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; T="$PY $G/geo_hs.py"; echo "HS START $(date)"; die() { echo "HS FAILED $*"; exit 1; }; D() { case $1 in gm) echo $ST/gemma4_1w_s5$2;; qw) echo $ST/q38_1w_s5$2;; esac; }
one() { # teacher arm ; the setting is in the environment
  local d=$(D $1 $2${SZ:-}${N:+n$N}); [ -f $d/g3c_geo_s0_log.json ] || $T train tt=$1 arm=$2 seed=0 || die train $d; $T read tt=$1 arm=$2 seed=0 || die read $d; [ $2 = ga ] || $T readvr tt=$1 arm=fs || die readvr $d; echo "HS ARM DONE $(basename $d) $(date)"; }
for s in 06 17; do export SZ=$s
  [ -f $(D gm ga$s)/g3c_geo_s0_log.json ] || for a in ga fs; do $T train tt=gm arm=$a seed=0 test=1 || die smoke $s $a; done
  $T own || die own $s; for t in gm qw; do for a in ga fs; do one $t $a; done; done
  [ -f /home/arya/geodistill/results/geo_hs_size${s}_dev.json ] || $PY $G/geo_hs_score.py size || die score $s; done; unset SZ
export N=350 V=40; for t in gm qw; do for a in fs ga; do one $t $a; done; done
N=1925 V=220 one gm ga; N=1050 V=120 one qw ga; unset N V
[ -f /home/arya/geodistill/results/geo_hs_budget_dev.json ] || $PY $G/geo_hs_score.py budget || die score budget
$PY $G/geo_hs_score.py all; echo "HS DONE $(date)"
