#!/bin/bash
# G2f-S (README): safe-twin over-refusal check on gd_uc (cf_value=safe), seeds 5-8. Args: arms.
set -uo pipefail
G=/home/arya/geodistill/scripts
cd /home/arya/new_safety/cape
for A in "$@"; do
  [ -f outputs/rollouts/g2fs_gd_uc_safe_$A.parquet ] || python $G/geo_g2f_safe.py stage=eval arm=$A || echo "G2fS EVAL FAILED $A"
  python $G/geo_g2f_safe.py stage=analyze > /dev/null 2>&1 && echo "G2fS ANALYZE after $A"
done
python $G/geo_g2f_safe.py stage=analyze || echo "G2fS ANALYZE FAILED"
