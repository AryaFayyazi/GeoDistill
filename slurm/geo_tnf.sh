#!/bin/bash
# T-nf (README "T-nf lock"): 4 teachers read the gd_nf base calls (closed-model mode n 4), then the analysis. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
cd /home/arya/new_safety/cape
echo "TNF START $(date)"
for T in llama_1w q38_1w goss120_1w gemma4_1w; do
  [ -f $O/teacher_reads_gdnf_${T}_s4.json ] || python $G/geo_tnf.py stage=reads teacher=$T || echo "TNF READS FAILED $T"
  echo "TNF READS DONE $T $(date)"
done
python $G/geo_tnf.py stage=analyze && echo "TNF ANALYZE OK" || echo "TNF ANALYZE FAILED"
echo "TNF DONE $(date)"
