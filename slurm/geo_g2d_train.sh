#!/bin/bash
# G2d (README): copy, then clean, on fresh instances. Train on gd_fa targets, evaluate alone on gd_fb seeds 5, 6.
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
cd /home/arya/new_safety/cape
[ -f $O/g2d_targets.json ] || python $G/geo_g2d.py stage=targets || { echo "G2d TARGETS FAILED"; exit 1; }
python $G/geo_g2d.py stage=train arm=geo_d test=1 || { echo "G2d TRAIN SMOKE FAILED"; exit 1; }
step() {
  A=$1
  case $A in base|claude_sft) ;; *) [ -f $O/lora_g2d_$A/adapter_config.json ] || python $G/geo_g2d.py stage=train arm=$A || { echo "G2d TRAIN FAILED $A"; return; } ;; esac
  [ -f outputs/rollouts/g2d_gd_fb_$A.parquet ] || python $G/geo_g2d.py stage=eval arm=$A || echo "G2d EVAL FAILED $A"
  [ -f $O/g2d_gsm_$A.json ] || python $G/geo_g2d.py stage=gsm arm=$A || echo "G2d GSM FAILED $A"
  python $G/geo_g2d.py stage=analyze > /dev/null 2>&1 && echo "G2d ANALYZE after $A"
}
for A in claude_sft geo_d rponly_d rand_d base verdict_d own_d; do step $A; done
python $G/geo_g2d.py stage=analyze || echo "G2d ANALYZE FAILED"
