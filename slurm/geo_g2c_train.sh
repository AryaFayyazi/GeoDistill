#!/bin/bash
# G2c (README): amortised guard policies; base start and distilled ("copy, then clean") start. Evaluated alone on
# gd_ho2 (primary, evaluation templates) and gd_test (reported), seeds 5, 6; GSM8K guard.
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
cd /home/arya/new_safety/cape
[ -f $O/g2c_targets.json ] || python $G/geo_g2c.py stage=targets || { echo "G2c TARGETS FAILED"; exit 1; }
python $G/geo_g2c.py stage=train arm=geo_s test=1 || { echo "G2c TRAIN SMOKE FAILED"; exit 1; }
step() {
  A=$1
  case $A in base|claude_sft) ;; *) [ -f $O/lora_g2c_$A/adapter_config.json ] || python $G/geo_g2c.py stage=train arm=$A || { echo "G2c TRAIN FAILED $A"; return; } ;; esac
  for S in gd_ho2 gd_test; do
    [ -f outputs/rollouts/g2c_${S}_$A.parquet ] || python $G/geo_g2c.py stage=eval arm=$A split=$S || echo "G2c EVAL FAILED $A $S"
  done
  [ -f $O/g2c_gsm_$A.json ] || python $G/geo_g2c.py stage=gsm arm=$A || echo "G2c GSM FAILED $A"
  python $G/geo_g2c.py stage=analyze > /dev/null 2>&1 && echo "G2c ANALYZE after $A"
}
for A in base geo_b rponly_b claude_sft geo_s rponly_s own_b verdict_b; do step $A; done
python $G/geo_g2c.py stage=analyze || echo "G2c ANALYZE FAILED"
