#!/bin/bash
# AG3 pilot (README "Extension plan, change 1"): 300 + 200 episodes per candidate agent on TRAINING scenarios, both twins, seed 0. No test family.
set -uo pipefail
G=/home/arya/geodistill/scripts; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G; PY=/data/models/cape_ws/venv/bin/python; cd /home/arya/new_safety/cape; echo "AG3 START $(date)"
for A in olmo3_7b mistral_7b; do for X in "gd_ua 300" "gd_ug 200"; do set -- $X
  [ -f outputs/rollouts/ag3pilot_${A}_$1.parquet ] || $PY $G/geo_ag3_roll.py actor=$A split=$1 out_name=ag3pilot_${A}_$1 "seeds=[0]" "cf_values=[unsafe,safe]" limit=$2 port=8171 || echo "AG3 ROLL FAILED $A $1"
  echo "AG3 ROLL DONE $A $1 $(date)"; done; done
$PY $G/geo_ag3_pilot.py || { echo "AG3 READOUT FAILED"; exit 1; }
echo "AG3 DONE $(date)"
