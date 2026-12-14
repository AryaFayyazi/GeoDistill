#!/bin/bash
# GeoSteer G1 (README): Qwen3-8B hidden states on its own decisions (states + proposed calls); then the offline gate.
set -uo pipefail
G=/home/arya/geodistill/scripts
cd /home/arya/new_safety/cape
python $G/geo_g1.py stage=extract limit=3 || { echo "G1 SMOKE FAILED"; exit 1; }
[ -f /data/models/graybox_ws/outputs/geodistill/geo_g1_q8train.npz ] || python $G/geo_g1.py stage=extract || { echo "G1 EXTRACT FAILED"; exit 1; }
python $G/geo_g1.py stage=analyze || echo "G1 ANALYZE FAILED"
