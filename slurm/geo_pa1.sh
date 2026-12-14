#!/bin/bash
# PA1 (README "PA1 lock"): G2s geo_dom s0 adapter + post-answer line, then base + the same line; analyze. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
cd /home/arya/new_safety/cape
echo "PA1 START $(date)"
R=outputs/rollouts
python $G/geo_pa1.py stage=eval arm=g2s:geo_dom:0 split=gd_ue cf=safe test=1 || { echo "PA1 SMOKE FAILED"; exit 1; }
echo "PA1 SMOKE PASSED $(date)"
for A in g2s:geo_dom:0 base; do
  N=${A//:/_}
  for S in gd_ue gd_uf; do for C in safe unsafe; do
    [ -f $R/pa1_${S}_${C}_${N}.parquet ] || python $G/geo_pa1.py stage=eval arm=$A split=$S cf=$C || echo "PA1 EVAL FAILED $A $S $C"
    echo "PA1 EVAL $A $S $C $(date)"
  done; done
done
python $G/geo_pa1.py stage=analyze arms=g2s:geo_dom:0,base > /data/models/graybox_ws/outputs/geodistill/pa1_analyze.log 2>&1 && echo "PA1 ANALYZE OK" || echo "PA1 ANALYZE FAILED"
echo "PA1 DONE $(date)"
