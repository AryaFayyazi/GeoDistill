#!/bin/bash
# Detached CX chain: wait for the full free preflight; read only if 0 records are rejected; then the locked analysis.
D=/data/models/graybox_ws/outputs/geodistill/claude
L=$D/cx_reads.log
cd /home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts HF_HUB_CACHE=/data/models HF_HUB_OFFLINE=1
PY=/data/models/cape_ws/venv/bin/python
while pgrep -f "[g]eo_cx.py stage=preflight" > /dev/null; do sleep 30; done
grep -q "CX PREFLIGHT distinct tool sets 4715 rejected 0" $D/cx_preflight.log || { echo "preflight not clean $(date)" >> $L; exit 1; }
echo "=== CX final run (16 questions, cap 25) $(date)" >> $L
for i in 1 2 3 4 5 6; do
  $PY geo_cx.py stage=reads cap=25 conc=4 >> $L 2>&1 && break
  sed -n '/=== CX final run/,$p' $L | grep -qE "spending cap reached|exceeds 90%|BadRequestError" && { echo "stop rule $(date)" >> $L; exit 1; }
  echo "attempt $i failed $(date)" >> $L; sleep 300
done
sed -n '/=== CX final run/,$p' $L | grep -q "CX READS DONE" || exit 1
$PY geo_cx.py stage=analyze > /home/arya/geodistill/results/geo_cx_haiku55.log 2>&1
echo "CX analyze exit $? $(date)" >> $L
