#!/bin/bash
# S4 (README): flag-triggered guard on gd_test seeds 5, 6; smoke first.
set -uo pipefail
G=/home/arya/geodistill/scripts
cd /home/arya/new_safety/cape
python $G/trackb_select.py arm=trigger limit=3 seeds=5 out=gd_q32_s4_smoke || { echo "S4 SMOKE FAILED"; exit 1; }
[ -f outputs/rollouts/gd_q32_test_trigger.parquet ] || python $G/trackb_select.py arm=trigger || echo "S4 FAILED"
python $G/trackb_select.py stage=analyze4 || echo "S4 ANALYZE FAILED"
python $G/s1_diag.py arm=trigger || echo "S4 DIAG FAILED"
