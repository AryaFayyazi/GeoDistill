#!/bin/bash
# QC (README "QC lock"): link the ST q38_1w adapters as sq* -> 9 reads of the gd_nm base-rollout calls -> QC analysis (geometry
# student combined read-out vs the equal-cost verdict student at the gate). Needs NM base rollouts + base read. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts
PY=/data/models/cape_ws/venv/bin/python
cd /home/arya/new_safety/cape
test -s /data/models/graybox_ws/outputs/geodistill/g3c_read_base_gd_nm.json || { echo "QC NO BASE READ FAILED"; exit 1; }
echo "QC START $(date)"
$PY $G/geo_qc.py stage=links || { echo "QC LINKS FAILED"; exit 1; }
for M in $($PY -c "import sys; sys.path.insert(0,'$G'); import geo_qc; print(' '.join(geo_qc.READ_MODELS))"); do
  $PY $G/geo_qc.py stage=read model=$M || { echo "QC READ FAILED $M"; exit 1; }; echo "QC READ $M $(date)"; done
$PY $G/geo_qc.py stage=analyze || { echo "QC ANALYZE FAILED"; exit 1; }
echo "QC DONE $(date)"
