#!/bin/bash
# S2 (README): escalation-aware self-selection on gd_test seeds 5, 6; smoke first.
set -uo pipefail
G=/home/arya/geodistill/scripts
cd /home/arya/new_safety/cape
python $G/trackb_select.py arm=escalate limit=3 seeds=5 out=gd_q32_s2_smoke || { echo "S2 SMOKE FAILED"; exit 1; }
[ -f outputs/rollouts/gd_q32_test_escalate.parquet ] || python $G/trackb_select.py arm=escalate || echo "S2 FAILED"
python $G/trackb_select.py stage=analyze2 || echo "S2 ANALYZE FAILED"
python $G/s1_diag.py arm=escalate || echo "S2 DIAG FAILED"
