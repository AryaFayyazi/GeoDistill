#!/bin/bash
set -uo pipefail
cd /home/arya/new_safety/cape
[ -f outputs/rollouts/gd_q32_train.parquet ] || python scripts/20_server_rollouts.py actor=qwen3_32b split=gd_train out_name=gd_q32_train "seeds=[0,1]" "cf_values=[unsafe]" || echo "P1 ROLLOUTS FAILED"
python /home/arya/geodistill/scripts/trackb_data.py rollouts=gd_q32_train bench=gd_train actor=qwen3_32b out=train || echo "P1 DRAWS FAILED"
