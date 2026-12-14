#!/bin/bash
# TSK (README "TSK lock"): teacher skyline reads on gd_nk then gd_nh (4 teachers, closed mode n=4) -> analysis. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts
PY=/data/models/cape_ws/venv/bin/python   # as geo_nh.sh (slurm/run.sh activates this venv; vllm inside)
cd /home/arya/new_safety/cape
echo "TSK START $(date)"
for S in gd_nk gd_nh; do
  for T in llama_1w q38_1w goss120_1w gemma4_1w; do
    $PY $G/geo_tsk.py stage=reads split=$S teacher=$T || { echo "TSK READ FAILED $S $T"; exit 1; }; echo "TSK READ $S $T $(date)"; done
  $PY $G/geo_tsk.py stage=analyze split=$S || { echo "TSK ANALYZE FAILED $S"; exit 1; }
done
echo "TSK DONE $(date)"
