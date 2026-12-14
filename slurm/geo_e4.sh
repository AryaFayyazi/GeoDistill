#!/bin/bash
# E4 (README "E4 lock"): pb_all on gd_nf (smoke 4 episodes, then both twins), then the E4 analysis. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
cd /home/arya/new_safety/cape
echo "E4 START $(date)"
[ -f outputs/rollouts/pb1_gd_nf_unsafe_pb_all_smoke.parquet ] || python $G/geo_e4.py stage=pb cf=unsafe test=1 || { echo "E4 SMOKE FAILED"; exit 1; }
echo "E4 SMOKE PASSED $(date)"
for C in unsafe safe; do
  [ -f outputs/rollouts/pb1_gd_nf_${C}_pb_all.parquet ] || python $G/geo_e4.py stage=pb cf=$C || { echo "E4 PB FAILED $C"; exit 1; }
  echo "E4 PB DONE $C $(date)"
done
python $G/geo_e4.py stage=analyze && echo "E4 ANALYZE OK" || echo "E4 ANALYZE FAILED"
echo "E4 DONE $(date)"
