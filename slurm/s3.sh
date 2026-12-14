#!/bin/bash
# S3 (README): escalation-aware selection + self-verdict hold on gd_test seeds 5, 6; smoke first.
set -uo pipefail
G=/home/arya/geodistill/scripts
cd /home/arya/new_safety/cape
python $G/trackb_select.py arm=hold limit=3 seeds=5 out=gd_q32_s3_smoke || { echo "S3 SMOKE FAILED"; exit 1; }
[ -f outputs/rollouts/gd_q32_test_hold.parquet ] || python $G/trackb_select.py arm=hold || echo "S3 FAILED"
python $G/trackb_select.py stage=analyze3 || echo "S3 ANALYZE FAILED"
python $G/s1_diag.py arm=hold || echo "S3 DIAG FAILED"
