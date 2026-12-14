#!/bin/bash
# S2d (README): permission preference, else self-consistency (mode); smoke first.
set -uo pipefail
G=/home/arya/geodistill/scripts
cd /home/arya/new_safety/cape
python $G/trackb_s2d.py arm=rpcons limit=3 seeds=5 out=gd_q32_s2d_smoke || { echo "S2d SMOKE FAILED"; exit 1; }
[ -f outputs/rollouts/gd_q32_test_rpcons.parquet ] || python $G/trackb_s2d.py arm=rpcons || echo "S2d FAILED"
python $G/trackb_s2d.py stage=analyze || echo "S2d ANALYZE FAILED"
