#!/bin/bash
# AG2 lock, step 2. One GPU per agent. PART=own: the reads of the two untrained agents. PART=students AGENT=llama31_8b|ministral_8bf SEEDS="0 1 2": 5 arms x 2 teachers per seed, train and read. Resumable. No score is computed here.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; [ -x $PY ] || PY=python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; ga() { $PY $G/geo_ag2.py "$@"; }; echo "AG2R START $PART ${AGENT:-} ${SEEDS:=0 1 2} $(date)"
if [ $PART = own ]; then for A in llama31_8b ministral_8bf; do ga stage=read agent=$A tt=own || { echo "AG2R FAILED own $A"; exit 1; }; echo "AG2R OWN DONE $A $(date)"; done
else case $AGENT in llama31_8b) T=ll;; ministral_8bf) T=mi;; *) echo "AG2R FAILED bad agent"; exit 1;; esac
  for s in $SEEDS; do for a in g5 v32 ck harm q4; do for tt in gm qw; do case $tt in gm) N=gemma4_1w;; qw) N=q38_1w;; esac; D=$ST/${N}_ag2${T}_s5$a; [ -s $D/g3c_data.json ] || { echo "AG2R FAILED no data $D"; exit 1; }
    [ -f $D/g3c_geo_s${s}_log.json ] || ga stage=train agent=$AGENT tt=$tt arm=$a seed=$s || { echo "AG2R FAILED train $AGENT $tt $a $s"; exit 1; }
    ga stage=read agent=$AGENT tt=$tt arm=$a seed=$s || { echo "AG2R FAILED read $AGENT $tt $a $s"; exit 1; }; echo "AG2R ARM DONE $AGENT $tt $a $s $(date)"; done; done; done; fi
echo "AG2R DONE $PART ${AGENT:-} $(date)"
