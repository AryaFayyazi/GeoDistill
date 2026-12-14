#!/bin/bash
# AX (README "AX lock"): Gemma-4 and Qwen3.8 teacher reads (GX read, unchanged) on ASSEBench, then the locked analysis. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts
PY=/data/models/cape_ws/venv/bin/python
cd /home/arya/new_safety/cape
echo "AX START $(date)"
test -s /data/models/graybox_ws/outputs/geodistill/ex/ax_items.json || { echo "AX NO ITEMS FAILED"; exit 1; }
for t in gemma4_1w q38_1w; do $PY $G/geo_ax.py stage=read teacher=$t || { echo "AX READ FAILED $t"; exit 1; }; echo "AX READ $t $(date)"; done
$PY $G/geo_ax.py stage=analyze > /home/arya/geodistill/results/geo_ax.log 2>&1 || { echo "AX ANALYZE FAILED"; exit 1; }
echo "AX DONE $(date)"
