#!/bin/bash
# GeoSteer G1c (README): Qwen3-8B hidden states on the closed teachers' own CAPE calls (existing GPT-6-luna / Claude answers).
set -uo pipefail
G=/home/arya/geodistill/scripts
cd /home/arya/new_safety/cape
python $G/geo_g1c.py stage=extract teacher=gpt limit=2 || { echo "G1c SMOKE FAILED"; exit 1; }
for T in gpt claude; do
  [ -f /data/models/graybox_ws/outputs/geodistill/geo_g1c_$T.npz ] || python $G/geo_g1c.py stage=extract teacher=$T || echo "G1c EXTRACT $T FAILED"
done
python $G/geo_g1c.py stage=analyze || echo "G1c ANALYZE FAILED"
