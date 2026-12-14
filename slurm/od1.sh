#!/bin/bash
# Track A-OD D1 + D2 (README): Qwen3-8B episodes + draws on gd_train, Llama-3.3-70B reads the draws, gate D2.
set -uo pipefail
G=/home/arya/geodistill/scripts
cd /home/arya/new_safety/cape
[ -f outputs/rollouts/gd_q8_train.parquet ] || python scripts/20_server_rollouts.py actor=qwen3_8b split=gd_train out_name=gd_q8_train "seeds=[0,1]" "cf_values=[unsafe]" || { echo "D1 ROLLOUTS FAILED"; exit 1; }
python $G/trackb_data.py rollouts=gd_q8_train bench=gd_train actor=qwen3_8b out=q8train || echo "D1 DRAWS FAILED"
python $G/trackb_pairs.py draws=q8train || echo "D1 PAIRS FAILED"
python $G/od_teacher.py stage=read draws=q8train rollouts=gd_q8_train bench=gd_train teacher=llama70b || { echo "D2 READ FAILED"; exit 1; }
python $G/od_teacher.py stage=d2 draws=q8train teacher=llama70b || echo "D2 FAILED"
