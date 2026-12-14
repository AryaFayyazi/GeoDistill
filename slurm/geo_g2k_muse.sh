#!/bin/bash
# G2k-T amendment 3: Muse-Glimmer-30B one-word read (exact + closed s8) on the pilot units; vLLM 0.30 env.
set -uo pipefail
cd /home/arya/new_safety/cape
echo "G2kM START $(date)"
/data/models/cape_ws/envs/v030/bin/python /home/arya/geodistill/scripts/geo_g2k_pilot.py stage=read teacher=muse_1w || echo "G2kT READ FAILED muse_1w"
echo "G2kM END $(date)"
