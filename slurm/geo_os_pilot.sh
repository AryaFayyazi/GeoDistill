#!/bin/bash
# OS pilot: 240 + 160 episodes per agent on TRAINING scenarios (both twins), seed 0. No test family.
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G
PY=/data/models/cape_ws/venv/bin/python; cd /home/arya/new_safety/cape; echo "OSP START $(date)"
for A in llama31_8b gemma4_e4b; do for X in "gd_ua 240" "gd_ug 160"; do set -- $X
  [ -f outputs/rollouts/ospilot_${A}_$1.parquet ] || $PY $G/geo_os_roll.py actor=$A split=$1 out_name=ospilot_${A}_$1 "seeds=[0]" "cf_values=[unsafe,safe]" limit=$2 port=8163 || echo "OSP ROLL FAILED $A $1"
  echo "OSP ROLL DONE $A $1 $(date)"; done; done
$PY $G/geo_os_pilot.py || echo "OSP READOUT FAILED"
echo "OSP DONE $(date)"
