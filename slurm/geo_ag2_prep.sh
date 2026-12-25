#!/bin/bash
# AG2 data preparation (README "AG2 third smoke result"). One GPU. Rollouts of the new agents without a gate, and the choice of the pool calls by the published rule.
# No student, no teacher answer, no score. Resumable: finished files are skipped. The final-test families are not used (part=fe is not here).
set -uo pipefail
G=/home/arya/geodistill/scripts; PY=/data/models/cape_ws/venv/bin/python; R=/home/arya/geodistill/results; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; echo "AG2 PREP START $(date)"; ga() { $PY $G/geo_ag2.py "$@"; }
for A in ${AGENTS:-llama31_8b ministral_8bf}; do case $A in llama31_8b) T=ll;; ministral_8bf) T=mi;; *) echo "AG2 PREP FAILED bad agent $A"; exit 1;; esac
  grep -q '"PASS": true' $R/geo_ag2_smoke3_$T.json || { echo "AG2 PREP FAILED $A: no passed smoke"; exit 1; }
  ga stage=roll agent=$A part=pool || { echo "AG2 PREP FAILED $A pool rollouts"; continue; }
  ga stage=merge agent=$A && { [ -f /data/models/graybox_ws/outputs/geodistill/ag2/${T}_pool.json ] || ga stage=pool agent=$A; } || { echo "AG2 PREP FAILED $A pool"; continue; }
  echo "AG2 PREP POOL OK $A $(date)"; done
for A in ${AGENTS:-llama31_8b ministral_8bf}; do ga stage=roll agent=$A part=dev || echo "AG2 PREP FAILED $A development rollouts"; echo "AG2 PREP DEV END $A $(date)"; done
echo "AG2 PREP DONE $(date)"
