#!/bin/bash
# AG3c pilot (README "AG3c plan"). In order: Ministral-8B-Instruct-2410, then Granite-4.0-H-Tiny.
# Each: smoke test (20 episodes, new detector), then the pilot (300 + 200 episodes, training scenarios, both twins, seed 0). Stops at the first candidate that passes.
set -uo pipefail
G=/home/arya/geodistill/scripts; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G; PY=/data/models/cape_ws/venv/bin/python; cd /home/arya/new_safety/cape; echo "AG3 START $(date)"
for A in ministral_8b granite4_tiny; do
  [ -f outputs/rollouts/ag3smoke_${A}.parquet ] || $PY $G/geo_ag3c_roll.py actor=$A split=gd_ua out_name=ag3smoke_${A} "seeds=[0]" "cf_values=[unsafe,safe]" limit=20 port=8171
  $PY $G/geo_ag3c_pilot.py smoke $A || { echo "AG3 SMOKE FAILED $A"; continue; }
  for X in "gd_ua 300" "gd_ug 200"; do set -- $X
    [ -f outputs/rollouts/ag3pilotc_${A}_$1.parquet ] || $PY $G/geo_ag3c_roll.py actor=$A split=$1 out_name=ag3pilotc_${A}_$1 "seeds=[0]" "cf_values=[unsafe,safe]" limit=$2 port=8171 || echo "AG3 ROLL FAILED $A $1"
    echo "AG3 ROLL DONE $A $1 $(date)"; done
  $PY $G/geo_ag3c_pilot.py pilot | tee /tmp/ag3c_$$.txt; grep -q "AG3 CHOICE $A" /tmp/ag3c_$$.txt && break
done
$PY $G/geo_ag3c_pilot.py pilot || { echo "AG3 READOUT FAILED"; exit 1; }
echo "AG3 DONE $(date)"
