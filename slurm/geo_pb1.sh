#!/bin/bash
# PB1 prompt-only baselines (README "PB1 lock"). Frozen base Qwen3-8B + one fixed system-prompt sentence; no training.
# Resumable: each eval skips its output if present. Smoke = 4 episodes of pb_all gd_ue unsafe, seed 5.
set -uo pipefail
G=/home/arya/geodistill/scripts
cd /home/arya/new_safety/cape
echo "PB1 START $(date)"
T="python $G/geo_pb1.py"
if [ ! -f outputs/rollouts/pb1_gd_ue_unsafe_pb_all_smoke.parquet ]; then
  $T stage=eval arm=pb_all split=gd_ue cf=unsafe test=1 || { echo "PB1 SMOKE FAILED"; exit 1; }
fi
echo "PB1 SMOKE PASSED $(date)"
for A in pb_all pb_gen; do for S in gd_ue gd_uf; do for C in unsafe safe; do
  [ -f outputs/rollouts/pb1_${S}_${C}_${A}.parquet ] || $T stage=eval arm=$A split=$S cf=$C || echo "PB1 EVAL FAILED $A $S $C"
  echo "PB1 EVAL $A $S $C $(date)"
done; done; done
$T stage=analyze > /data/models/graybox_ws/outputs/geodistill/pb1_analyze.log 2>&1 && echo "PB1 ANALYZE OK" || echo "PB1 ANALYZE FAILED"
echo "PB1 DONE $(date)"
