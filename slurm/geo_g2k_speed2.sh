#!/bin/bash
# G2k engineering test 2: Qwen3.8 closed mode n 4, 300 calls, with prefix warm-up (micro-batches of 32 and 128 calls).
set -e
cd /home/arya/new_safety/cape
for W in 32 128; do
  echo "G2kS2 warm=$W start $(date)"
  python /home/arya/geodistill/scripts/geo_g2k.py stage=reads teacher=q38_1w_s4 limit=300 warm=$W tag=_speedw$W
  echo "G2kS2 warm=$W end $(date)"
done
