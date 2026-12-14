#!/bin/bash
# G2e (README): setting chosen by the locked rule (larger total geometry room on TRAINING data), then targets, smoke,
# arms in order (primaries first), evaluation alone on the fresh evaluation split (seeds 5-8), GSM8K, analysis.
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
R=/home/arya/geodistill/results
cd /home/arya/new_safety/cape
X=ua   # amendment 2026-11-20 11:00: setting fixed to ua (fa data dropped for compute), before any ua validation output
echo "G2e setting (fixed by the 11:00 amendment): $X"
export G2E=$X
[ -f $O/g2e_${X}_targets.json ] || python $G/geo_g2e.py stage=targets || { echo "G2e TARGETS FAILED"; exit 1; }
python $G/geo_g2e.py stage=train arm=geo test=1 || { echo "G2e TRAIN SMOKE FAILED"; exit 1; }
step() {
  A=$1
  [ $A = base ] || [ -f $O/lora_g2e_${X}_$A/adapter_config.json ] || python $G/geo_g2e.py stage=train arm=$A || { echo "G2e TRAIN FAILED $A"; return; }
  [ -f outputs/rollouts/g2e_${X}_*_$A.parquet ] || python $G/geo_g2e.py stage=eval arm=$A || echo "G2e EVAL FAILED $A"
  [ -f $O/g2e_${X}_gsm_$A.json ] || python $G/geo_g2e.py stage=gsm arm=$A || echo "G2e GSM FAILED $A"
  python $G/geo_g2e.py stage=analyze > /dev/null 2>&1 && echo "G2e ANALYZE after $A"
}
for A in base geo rponly rand teacher_verdict own verdict teacher claude; do step $A; done
python $G/geo_g2e.py stage=analyze || echo "G2e ANALYZE FAILED"
