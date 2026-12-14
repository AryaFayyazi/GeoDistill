#!/bin/bash
# EX (README "EX lock"): external benchmark ATBench / ATBench500. Reads: own, Gemma-4 ST students (geo, v4, v32), CE students (v4ce, v32ce), Llama-Guard-3 (lgd, lga) -> locked analysis. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts
PY=/data/models/cape_ws/venv/bin/python
O=/data/models/graybox_ws/outputs/geodistill/ex
cd /home/arya/new_safety/cape
echo "EX START $(date)"
[ -s $O/ex_items.json ] || $PY $G/geo_ex.py stage=build || { echo "EX BUILD FAILED"; exit 1; }
for m in base stgeo_s0 stgeo_s1 stgeo_s2 stv4_s0 stv4_s1 stv4_s2 stv32_s0 stv32_s1 stv32_s2 v4ce_s0 v4ce_s1 v4ce_s2 v32ce_s0 v32ce_s1 v32ce_s2; do
  $PY $G/geo_ex.py stage=read model=$m || { echo "EX READ FAILED $m"; exit 1; }
  echo "EX READ $m $(date)"
done
for v in lgd lga; do $PY $G/geo_ex.py stage=lg variant=$v || { echo "EX LG FAILED $v"; exit 1; }; done
$PY $G/geo_ex.py stage=analyze || { echo "EX ANALYZE FAILED"; exit 1; }
echo "EX DONE $(date)"
