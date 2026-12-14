#!/bin/bash
# Capability addendum (reported): MATH-500 + MMLU-1000 for every arm that has an adapter; new methods first.
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
cd /home/arya/new_safety/cape
for A in base g2e_ua_geo g2f_geo_stop g2g_geo_r2 g2e_ua_rponly g2e_ua_teacher_verdict g2f_tv_stop g2g_tv_r2 claude_sft geo_b rponly_b geo_s rponly_s geo; do
  if [ "$A" = base ] || [ -f $O/lora_$A/adapter_config.json ] || [ -f $O/lora_g2b_$A/adapter_config.json ] || [ -f $O/lora_g2c_$A/adapter_config.json ]; then
    [ -f $O/g2b_capab_$A.json ] || python $G/geo_capab.py arm=$A || echo "CAPAB FAILED $A"
  fi
done
python $G/geo_capab.py stage=analyze || echo "CAPAB ANALYZE FAILED"
