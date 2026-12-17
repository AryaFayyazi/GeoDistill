#!/bin/bash
# V3 teacher question screen (README "V3 question screen"). Used data, no training. One GPU. Resumable (500-call chunks).
set -uo pipefail
G=/home/arya/geodistill/scripts; O=/data/models/graybox_ws/outputs/geodistill; PY=/data/models/cape_ws/venv/bin/python
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G
cd /home/arya/new_safety/cape; echo "V3S START $(date)"
for T in gemma4_1w q38_1w; do
  [ -f $O/teacher_reads_v3screen_${T}_s32.json ] || $PY $G/geo_v3_screen.py stage=reads teacher=$T || { echo "V3S READ FAILED $T"; exit 1; }
  echo "V3S READ DONE $T $(date)"
  $PY $G/geo_v3_screen.py stage=analyze teachers=$T || { echo "V3S ANALYZE FAILED $T"; exit 1; }
done
$PY $G/geo_v3_screen.py stage=analyze || { echo "V3S ANALYZE FAILED"; exit 1; }
echo "V3S DONE $(date)"
