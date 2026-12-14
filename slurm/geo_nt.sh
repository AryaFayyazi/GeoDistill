#!/bin/bash
# NT (README "NT lock"): the NM teacher (geo_nm.TEACHER) reads the gd_nm base-rollout calls (geo_tsk.stage_reads unchanged) -> NT analysis (geometry student vs its teacher). Needs NM (base rollouts, student reads, z file). Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts
PY=/data/models/cape_ws/venv/bin/python
cd /home/arya/new_safety/cape
P=$($PY -c "import sys; sys.path.insert(0,'$G'); import geo_nm; print(geo_nm.PFX)")
for m in base ${P}geo_s0 ${P}geo_s1 ${P}geo_s2; do test -s /data/models/graybox_ws/outputs/geodistill/g3c_read_${m}_gd_nm.json || { echo "NT NO STUDENT READ $m FAILED"; exit 1; }; done
test -s /home/arya/geodistill/results/nmroot/results/geo_nm_z.json || { echo "NT NO Z FILE FAILED"; exit 1; }
echo "NT START $(date)"
$PY $G/geo_nt.py stage=reads || { echo "NT READ FAILED"; exit 1; }
$PY $G/geo_nt.py stage=analyze || { echo "NT ANALYZE FAILED"; exit 1; }
echo "NT DONE $(date)"
