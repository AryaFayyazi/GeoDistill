#!/bin/bash
# G2k engineering test 4 (diagnostic): does the Qwen3.8 prefix cache hit? 64 calls, block-aligned warm-up, cached-token
# counts printed per request.
set -e
cd /home/arya/new_safety/cape
echo "G2kS4 start $(date)"
python /home/arya/geodistill/scripts/geo_g2k.py stage=reads teacher=q38_1w_s4 limit=64 warm=32 tag=_speed4
echo "G2kS4 end $(date)"
