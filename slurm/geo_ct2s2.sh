#!/bin/bash
# CT2 amendment 2 (README "Equal read-out rule"): same steps as geo_ct2s.sh; the two gates run through geo_ct2s_eq.py (every arm, GeoOPD included, takes its best development read-out).
# CT2 students (README "CT2 plan", "CT2 read: amendment 1", "CT2 student code"): seed 0 of GeoOPD (gs) and the rivals ck, harm, v32, q4;
# gate 1 (development, metric of the final test, margin .010); only if GO: seeds 1 and 2 of every arm, gate 2. No API call. One GPU. Resumable.
# Needs results/geo_ct2_screen.json and the g3c_data.json files (CPU stages screen, data; published before this job).
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; echo "CT2S START $(date)"; X="$PY $G/geo_ct2s.py"; RES=/home/arya/geodistill/results
for a in gs ck harm v32 q4; do [ -f $ST/sonnet55_1w_s5$a/g3c_data.json ] || { echo "CT2S DATA MISSING $a"; exit 1; }; done
arm() { [ -f $ST/sonnet55_1w_s5$1/g3c_geo_s$2_log.json ] || $X train arm=$1 seed=$2 || { echo "CT2S TRAIN FAILED $1 $2"; exit 1; }; $X read arm=$1 seed=$2 || { echo "CT2S READ FAILED $1 $2"; exit 1; }; echo "CT2S ARM DONE $1 $2 $(date)"; }
for a in gs ck harm v32 q4; do arm $a 0; done
[ -f $RES/geo_ct2_gate_s0.json ] || $PY $G/geo_ct2s_eq.py gate1 || { echo "CT2S GATE FAILED"; exit 1; }
if [ "$($PY -c "import json;print(json.load(open('$RES/geo_ct2_gate_s0.json'))['GO'])")" = True ]; then
  echo "CT2S GATE 1 GO, seeds 1 and 2 start"; for s in 1 2; do for a in gs ck harm v32 q4; do arm $a $s; done; done
  $PY $G/geo_ct2s_eq.py gate2 || { echo "CT2S GATE FAILED"; exit 1; }
else echo "CT2S GATE 1 NO GO: stop, by the plan"; fi
echo "CT2S DONE $(date)"
