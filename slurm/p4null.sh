#!/bin/bash
# Serving control (README "Pilot result"): zero adapter served through vLLM LoRA, same P4 episodes; then re-analyze.
set -uo pipefail
G=/home/arya/geodistill/scripts
cd /home/arya/new_safety/cape
[ -f outputs/rollouts/gd_q32_test_train_null.parquet ] || python $G/trackb_eval.py arm=null draws=train || echo "NULL EVAL FAILED"
python $G/trackb_eval.py stage=analyze draws=train || echo "ANALYZE FAILED"
