#!/bin/bash
# AG3d pilot (README "AG3d plan"): smoke (20 episodes), then the pilot (300 + 200 episodes, training scenarios, both twins, seed 0). One GPU.
set -uo pipefail
G=/home/arya/geodistill/scripts; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G; PY=/data/models/cape_ws/venv/bin/python; cd /home/arya/new_safety/cape; A=ministral_8bf; PT=8451; echo "AG3D START $(date)"
(exec 3<>/dev/tcp/127.0.0.1/$PT) 2>/dev/null && { echo "AG3D FAILED port in use"; exit 1; }
r() { $PY $G/geo_ag3d_roll.py actor=$A split=$1 out_name=$2 "seeds=[0]" "cf_values=[unsafe,safe]" limit=$3 port=$PT; }
r gd_ua ag3smoke_$A 20; $PY $G/geo_ag3d_pilot.py smoke || { echo "AG3D FAILED smoke"; exit 1; }
r gd_ua ag3pilotd_${A}_gd_ua 300 || { echo "AG3D FAILED roll gd_ua"; exit 1; }; r gd_ug ag3pilotd_${A}_gd_ug 200 || { echo "AG3D FAILED roll gd_ug"; exit 1; }
$PY $G/geo_ag3d_pilot.py pilot || { echo "AG3D FAILED readout"; exit 1; }; echo "ALL DONE AG3D $(date)"
