#!/bin/bash
# GeoSteer G2b (README): train Qwen3-8B with the transplanted Claude geometry (frozen-base scores), evaluate alone.
# Order: smoke -> geo trained and evaluated first (earliest answer to the primary), then the control arms.
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
cd /home/arya/new_safety/cape
[ -f $O/g2b_weights.json ] || python $G/geo_g2b.py stage=data || { echo "G2b DATA FAILED"; exit 1; }
python $G/geo_g2b.py stage=train arm=geo_align test=1 || { echo "G2b TRAIN SMOKE FAILED"; exit 1; }
step() {  # $1 = arm: train (if needed), GSM8K, episodes
  A=$1
  if [ "$A" != base ]; then
    [ -f $O/lora_g2b_$A/adapter_config.json ] || python $G/geo_g2b.py stage=train arm=$A || { echo "G2b TRAIN FAILED $A"; return; }
  fi
  [ -f outputs/rollouts/gd_q8_test_g2b_$A.parquet ] || python $G/geo_g2b.py stage=eval arm=$A || echo "G2b EVAL FAILED $A"
  [ -f $O/g2b_gsm_$A.json ] || python $G/geo_g2b.py stage=gsm arm=$A || echo "G2b GSM FAILED $A"
  python $G/geo_g2b.py stage=analyze > /dev/null 2>&1 && echo "G2b ANALYZE after $A"
}
for A in base geo claude_sft uniform verdict own geo_align geo_fixedrp; do step $A; done
python $G/geo_g2b.py stage=analyze || echo "G2b ANALYZE FAILED"
