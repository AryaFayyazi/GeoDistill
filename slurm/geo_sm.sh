#!/bin/bash
# SM (README "SM lock"): sample-matched teacher reads (question 0, n = 32, closed mode) for the 4 open teachers on the 8,453 G3c
# pool calls, then the teacher-level analysis. Resumable (partial files). CPU analysis at the end.
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
cd /home/arya/new_safety/cape
echo "SM START $(date)"
for T in gemma4_1w llama_1w goss120_1w q38_1w; do
  for P in uab ug; do
    D=q8$P
    [ -f $O/teacher_reads_${D}_${T}_s32.json ] || python $G/geo_sm.py stage=read teacher=$T part=$P || { echo "SM READ FAILED $T $P"; exit 1; }
    echo "SM READ DONE $T $P $(date)"
  done
done
python $G/geo_sm.py stage=analyze || { echo "SM ANALYZE FAILED"; exit 1; }
echo "SM DONE $(date)"
