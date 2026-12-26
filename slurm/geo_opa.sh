#!/bin/bash
# OPA lock (README "OPA lock"). One GPU. AGENT=qwen3_8b|llama31_8b|ministral_8bf: GeoOPD of this agent on another agent's calls, 2 teachers per seed, train and read. Resumable. No score is computed here.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; [ -x $PY ] || PY=python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; ga() { $PY $G/geo_ag2.py "$@"; }; echo "OPA START ${AGENT:-} ${SEEDS:=0 1 2} $(date)"
case ${AGENT:-} in qwen3_8b) T=q8_fromll;; llama31_8b) T=ll_frommi;; ministral_8bf) T=mi_fromq8;; *) echo "OPA FAILED bad agent"; exit 1;; esac
for s in $SEEDS; do for tt in gm qw; do case $tt in gm) N=gemma4_1w;; qw) N=q38_1w;; esac; D=$ST/${N}_ag2${T}_s5g5; [ -s $D/g3c_data.json ] || { echo "OPA FAILED no data $D"; exit 1; }
  [ -f $D/g3c_geo_s${s}_log.json ] || ga stage=train agent=$AGENT tt=$tt arm=g5x seed=$s || { echo "OPA FAILED train $AGENT $tt $s"; exit 1; }
  ga stage=read agent=$AGENT tt=$tt arm=g5x seed=$s || { echo "OPA FAILED read $AGENT $tt $s"; exit 1; }; echo "OPA STUDENT DONE $AGENT $tt $s $(date)"; done; done
echo "OPA DONE ${AGENT:-} $(date)"
