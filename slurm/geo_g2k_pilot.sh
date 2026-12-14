#!/bin/bash
# G2k-T teacher pilot (README "G2k-T", amendment 1): training data only; one-word read-out only; 5 teacher reads, then analyze.
set -uo pipefail
J="python /home/arya/geodistill/scripts/geo_g2k_pilot.py"
O=/data/models/graybox_ws/outputs/geodistill
cd /home/arya/new_safety/cape
echo "G2kT START $(date)"
for T in llama_1w llama_kv16 q38_1w goss120_1w gemma4_1w; do
  [ -f $O/g2k_pilot_reads_$T.json ] || $J stage=read teacher=$T || echo "G2kT READ FAILED $T"
  $J stage=analyze > /dev/null 2>&1 && echo "G2kT ANALYZE after $T $(date)"
done
$J stage=analyze
echo "G2kT DONE $(date)"
