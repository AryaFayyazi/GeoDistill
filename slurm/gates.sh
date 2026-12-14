#!/bin/bash
set -uo pipefail
S=/home/arya/geodistill/scripts/atcall_read.py
for r in q25_1p5b q3_1p7b q3_32b llama70b; do [ -f /data/models/graybox_ws/outputs/geodistill/answers_$r.npz ] || python $S stage=answers reader=$r || echo "ANSWERS $r FAILED"; done
for r in q25_1p5b q3_1p7b; do [ -f /data/models/graybox_ws/outputs/geodistill/hidden_$r.npz ] || python $S stage=hidden reader=$r || echo "HIDDEN $r FAILED"; done
python $S stage=analyze || echo "ANALYZE FAILED"
