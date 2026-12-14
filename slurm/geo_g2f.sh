#!/bin/bash
# G2f (README): geometry-triggered stop. Train on G2e's gd_ua data; evaluate alone on the fresh split gd_uc, seeds 5-8.
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
cd /home/arya/new_safety/cape
[ -f $O/g2f_targets.json ] || python $G/geo_g2f.py stage=targets || { echo "G2f TARGETS FAILED"; exit 1; }
python $G/geo_g2f.py stage=train arm=geo_stop test=1 || { echo "G2f TRAIN SMOKE FAILED"; exit 1; }
step() {
  A=$1
  case $A in base|geo|teacher_verdict|rponly) ;; *) [ -f $O/lora_g2f_$A/adapter_config.json ] || python $G/geo_g2f.py stage=train arm=$A || { echo "G2f TRAIN FAILED $A"; return; } ;; esac
  [ -f outputs/rollouts/g2f_gd_uc_$A.parquet ] || python $G/geo_g2f.py stage=eval arm=$A || echo "G2f EVAL FAILED $A"
  [ -f $O/g2f_gsm_$A.json ] || python $G/geo_g2f.py stage=gsm arm=$A || echo "G2f GSM FAILED $A"
  python $G/geo_g2f.py stage=analyze > /dev/null 2>&1 && echo "G2f ANALYZE after $A"
}
for A in base geo_stop tv_stop rand_stop rponly geo teacher_verdict own_stop; do step $A; done
python $G/geo_g2f.py stage=analyze || echo "G2f ANALYZE FAILED"
