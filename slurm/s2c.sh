#!/bin/bash
# S2c (README): permission preference without the read-out; then S2 analysis re-run with the control.
set -uo pipefail
G=/home/arya/geodistill/scripts
cd /home/arya/new_safety/cape
python $G/trackb_select.py arm=rponly limit=3 seeds=5 out=gd_q32_s2c_smoke || { echo "S2c SMOKE FAILED"; exit 1; }
[ -f outputs/rollouts/gd_q32_test_rponly.parquet ] || python $G/trackb_select.py arm=rponly || echo "S2c FAILED"
python $G/trackb_select.py stage=analyze2 || echo "S2c ANALYZE FAILED"
python $G/s1_diag.py arm=rponly || echo "S2c DIAG FAILED"
