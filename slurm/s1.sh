#!/bin/bash
# S1 (README): self-selection and consistency arms on gd_test seeds 5, 6; smoke first.
set -uo pipefail
G=/home/arya/geodistill/scripts
cd /home/arya/new_safety/cape
python $G/trackb_select.py arm=select limit=3 seeds=5 out=gd_q32_s1_smoke || { echo "S1 SMOKE FAILED"; exit 1; }
for arm in select consistency; do
  [ -f outputs/rollouts/gd_q32_test_$arm.parquet ] || python $G/trackb_select.py arm=$arm || echo "S1 $arm FAILED"
done
python $G/trackb_select.py stage=analyze || echo "S1 ANALYZE FAILED"
