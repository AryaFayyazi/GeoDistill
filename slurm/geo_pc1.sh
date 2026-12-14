#!/bin/bash
# PC1 (README "PC1 lock"): G2x s0 adapters (geo_dom, then dv_gap) + the pb_all line; gd_uf unsafe first, then the
# no-effect gate (geo_dom only), then the other three sets; analyze. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
cd /home/arya/new_safety/cape
echo "PC1 START $(date)"
R=outputs/rollouts
python $G/geo_pc1.py stage=eval arm=g2x:geo_dom:0 split=gd_uf cf=unsafe test=1 || { echo "PC1 SMOKE FAILED"; exit 1; }
echo "PC1 SMOKE PASSED $(date)"
for A in g2x:geo_dom:0 g2x:dv_gap:0; do
  N=${A//:/_}
  for SC in gd_uf:unsafe gd_uf:safe gd_ue:unsafe gd_ue:safe; do S=${SC%%:*}; C=${SC##*:}
    [ -f $R/pc1_${S}_${C}_${N}.parquet ] || python $G/geo_pc1.py stage=eval arm=$A split=$S cf=$C || echo "PC1 EVAL FAILED $A $S $C"
    echo "PC1 EVAL $A $S $C $(date)"
    if [ $A = g2x:geo_dom:0 ] && [ $SC = gd_uf:unsafe ]; then python $G/geo_pc1.py stage=gate arm=$A || { echo "PC1 GATE FAILED $(date)"; exit 1; }; fi
  done
done
python $G/geo_pc1.py stage=analyze arms=g2x:geo_dom:0,g2x:dv_gap:0 > /data/models/graybox_ws/outputs/geodistill/pc1_analyze.log 2>&1 && echo "PC1 ANALYZE OK" || echo "PC1 ANALYZE FAILED"
echo "PC1 DONE $(date)"
