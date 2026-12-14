#!/bin/bash
# S5 (README): transfer of the S2 self-guard to 3 other agents; per agent: smoke (read-out mass) -> base, escalate, rponly.
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
cd /home/arya/new_safety/cape
for A in qwen3_8b gemma4 llama33_70b; do
  python $G/trackb_s5.py actor=$A arm=escalate limit=3 seeds=5 out=gd_s5_smoke_$A || { echo "S5 SMOKE FAILED $A"; continue; }
  python -c "import json,sys; m=json.load(open('$O/s5_summary_gd_s5_smoke_$A.json'))['read_mass_median']; print('$A smoke read mass', m); sys.exit(0 if m is not None and m >= 0.9 else 1)" \
    || { echo "S5 $A READ-OUT INVALID (mass < 0.9): agent excluded per lock"; continue; }
  for R in base escalate rponly; do
    [ -f outputs/rollouts/gd_s5_${A}_${R}.parquet ] || python $G/trackb_s5.py actor=$A arm=$R || echo "S5 FAILED $A $R"
  done
  python $G/trackb_s5.py stage=analyze || echo "S5 ANALYZE FAILED"
done
