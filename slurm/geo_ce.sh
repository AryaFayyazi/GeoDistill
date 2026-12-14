#!/bin/bash
# CE (README "WF lock", review W9): hard-label CE verdict baselines for teacher Gemma-4. Smoke train -> HP grid at seed 0
# (v4ce, v32ce x 4 configs) -> pool-val reads -> select -> seeds 1, 2 of the chosen config -> reads on gd_nm and gd_wf. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts
PY=/data/models/cape_ws/venv/bin/python
T=gemma4_1w
D=/data/models/graybox_ws/outputs/geodistill/st
cd /home/arya/new_safety/cape
test -s /home/arya/new_safety/cape/outputs/rollouts/wf_gd_wf_safe_base.parquet || { echo "CE NO WF BASE FAILED"; exit 1; }
echo "CE START $(date)"
test -d $D/${T}_v4ce/lora_g3c_v4ce_lr1_e2_s0_test || $PY $G/geo_ce.py stage=train teacher=$T arm=v4ce lr=1 ep=2 seed=0 test=1 || { echo "CE SMOKE FAILED"; exit 1; }
echo "CE SMOKE PASSED $(date)"
for arm in v4ce v32ce; do for c in "0.5 2" "1 2" "2 2" "1 4"; do set -- $c
  N=$($PY $G/geo_ce.py stage=name teacher=$T arm=$arm lr=$1 ep=$2 seed=0 | tail -1)
  test -d $D/${T}_${arm}/lora_g3c_$N || $PY $G/geo_ce.py stage=train teacher=$T arm=$arm lr=$1 ep=$2 seed=0 || { echo "CE TRAIN FAILED $N"; exit 1; }
  $PY $G/geo_ce.py stage=read teacher=$T arm=$arm lr=$1 ep=$2 seed=0 split=pool_val || { echo "CE READ FAILED $N pool_val"; exit 1; }
  echo "CE GRID $N $(date)"; done; done
$PY $G/geo_ce.py stage=select teacher=$T || { echo "CE SELECT FAILED"; exit 1; }
for arm in v4ce v32ce; do for s in 0 1 2; do
  N=$($PY $G/geo_ce.py stage=name teacher=$T arm=$arm lr=best seed=$s | tail -1)
  test -d $D/${T}_${arm}/lora_g3c_$N || $PY $G/geo_ce.py stage=train teacher=$T arm=$arm lr=best seed=$s || { echo "CE TRAIN FAILED $N"; exit 1; }
  for sp in gd_nm gd_wf; do $PY $G/geo_ce.py stage=read teacher=$T arm=$arm lr=best seed=$s split=$sp || { echo "CE READ FAILED $N $sp"; exit 1; }; done
  echo "CE FINAL $N $(date)"; done; done
echo "CE DONE $(date)"
