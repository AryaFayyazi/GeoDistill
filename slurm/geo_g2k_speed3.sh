#!/bin/bash
# G2k engineering test 3: Qwen3.8 closed mode n 4, 300 calls, BLOCK-ALIGNED prefix warm-up (micro-batches of 32 calls).
# Speed only; compares with tests 1-2 (625-655 s per 300 calls). Same 300 calls as tests 1-2.
set -e
cd /home/arya/new_safety/cape
echo "G2kS3 start $(date)"
python /home/arya/geodistill/scripts/geo_g2k.py stage=reads teacher=q38_1w_s4 limit=300 warm=32 tag=_speedw32b
echo "G2kS3 end $(date)"
