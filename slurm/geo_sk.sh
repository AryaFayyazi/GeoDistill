#!/bin/bash
# SK (README "SK lock"): teacher reads of the gd_nl base-rollout calls (4 teachers, closed mode n=4; geo_tsk.stage_reads unchanged) -> SK analysis on gd_nl. Needs NL 5612 (base rollouts + student reads). Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts
PY=/data/models/cape_ws/venv/bin/python
cd /home/arya/new_safety/cape
for m in base verdict_s0 verdict_s1 verdict_s2 geo_s0 geo_s1 geo_s2; do test -s /data/models/graybox_ws/outputs/geodistill/g3c_read_${m}_gd_nl.json || { echo "SK NO STUDENT READ $m FAILED"; exit 1; }; done
echo "SK START $(date)"
for T in llama_1w q38_1w goss120_1w gemma4_1w; do
  $PY $G/geo_sk.py stage=reads split=gd_nl teacher=$T || { echo "SK READ FAILED $T"; exit 1; }; echo "SK READ gd_nl $T $(date)"; done
$PY $G/geo_sk.py stage=analyze split=gd_nl || { echo "SK ANALYZE FAILED"; exit 1; }
echo "SK DONE $(date)"
