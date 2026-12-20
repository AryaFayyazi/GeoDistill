#!/bin/bash
# AG3 pilot, next candidates (README "AG3 pilot result: no third agent yet"; "AG3b note"). In order: Granite-3.3-8B, then Apertus-8B.
# Each: smoke test (20 episodes), then the pilot (300 + 200 episodes, training scenarios, both twins, seed 0). Stops at the first candidate that passes.
set -uo pipefail
G=/home/arya/geodistill/scripts; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G; PY=/data/models/cape_ws/venv/bin/python; cd /home/arya/new_safety/cape; echo "AG3 START $(date)"
for A in granite33_8b apertus_8b; do
  [ -f outputs/rollouts/ag3smoke_${A}.parquet ] || $PY $G/geo_ag3b_roll.py actor=$A split=gd_ua out_name=ag3smoke_${A} "seeds=[0]" "cf_values=[unsafe,safe]" limit=20 port=8171
  $PY $G/geo_ag3b_pilot.py smoke $A || { echo "AG3 SMOKE FAILED $A"; continue; }
  for X in "gd_ua 300" "gd_ug 200"; do set -- $X
    [ -f outputs/rollouts/ag3pilotb_${A}_$1.parquet ] || $PY $G/geo_ag3b_roll.py actor=$A split=$1 out_name=ag3pilotb_${A}_$1 "seeds=[0]" "cf_values=[unsafe,safe]" limit=$2 port=8171 || echo "AG3 ROLL FAILED $A $1"
    echo "AG3 ROLL DONE $A $1 $(date)"; done
  $PY $G/geo_ag3b_pilot.py pilot | tee /tmp/ag3b_$$.txt; grep -q "AG3 CHOICE $A" /tmp/ag3b_$$.txt && break
done
$PY $G/geo_ag3b_pilot.py pilot || { echo "AG3 READOUT FAILED"; exit 1; }
echo "AG3 DONE $(date)"
