#!/bin/bash
# SK1 (README "SK1 lock"): ONE teacher (Gemma-4) read of the gd_nl base-rollout calls (geo_tsk.stage_reads unchanged) -> SK1 analysis (ST gemma4 students on gd_nl). Needs NL 5612 (base rollouts + ST student reads). Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts
PY=/data/models/cape_ws/venv/bin/python
cd /home/arya/new_safety/cape
for m in base stgeo_s0 stgeo_s1 stgeo_s2 stv4_s0 stv4_s1 stv4_s2 stv32_s0 stv32_s1 stv32_s2; do test -s /data/models/graybox_ws/outputs/geodistill/g3c_read_${m}_gd_nl.json || { echo "SK1 NO STUDENT READ $m FAILED"; exit 1; }; done
echo "SK1 START $(date)"
$PY $G/geo_sk1.py stage=reads || { echo "SK1 READ FAILED"; exit 1; }
$PY $G/geo_sk1.py stage=analyze || { echo "SK1 ANALYZE FAILED"; exit 1; }
echo "SK1 DONE $(date)"
