#!/bin/bash
# HS3 step A (README "HS3 plan"): training settings for the few-labels setting, seed 0. TT="gm qw" or one teacher. No score here. Continues from finished parts. One GPU with 48 GB or more.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; [ -x $PY ] || PY=python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/geodistill/kit:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; T="$PY $G/geo_hs3.py"; TT=${TT:-gm qw}; echo "HS3 START $TT $(date)"; die() { echo "HS3 FAILED $*"; exit 1; }
one() { # teacher arm calls validation lr epochs
  local d=$ST/$1_s5$2n$4lr${6%%e*}e$7; export N=$4 V=$5 LR=$6 EP=$7; local t=$3
  [ -f $d/g3c_geo_s0_log.json ] || { $T check && $T train tt=$t arm=$2 || die train $d; }; $T read tt=$t arm=$2 || die read $d; [ $2 = ga ] || $T readvr tt=$t arm=fs || die readvr $d; echo "HS3 ARM DONE $(basename $d) $(date)"; }
for t in $TT; do case $t in gm) F=gemma4_1w; C=1925; W=220;; qw) F=q38_1w; C=1050; W=120;; *) die teacher;; esac
  for x in 3e-4:4 3e-4:8 1e-4:8 1e-4:4 3e-4:2; do one $F fs $t 350 40 ${x%:*} ${x#*:}; done
  for x in 3e-4:2 1e-4:4 3e-4:4; do one $F ga $t $C $W ${x%:*} ${x#*:}; done; echo "HS3 TEACHER DONE $t $(date)"; done
echo "HS3 DONE $TT $(date)"
