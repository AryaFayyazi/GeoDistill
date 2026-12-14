#!/bin/bash
# G2j (README "G2j"): GeoPO, trained geometry-ranked preference policy with STOP; 4 arms x 3 training seeds;
# fresh test splits gd_ue (seen templates) and gd_uf (unseen templates), unsafe and safe twins.
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
J="python $G/geo_g2j.py"
cd /home/arya/new_safety/cape
echo "G2j START $(date)"
[ -f $O/geo_q8uab.npz ] || python $G/geo_g2h.py stage=merge || { echo "G2j MERGE FAILED"; exit 1; }
[ -f /home/arya/geodistill/results/geo_g2h_twins.json ] || python $G/geo_g2h.py stage=twins || echo "G2j TWINS FAILED"
[ -f $O/g2j_pairs.json ] || $J stage=pairs || { echo "G2j PAIRS FAILED"; exit 1; }
$J stage=ref test=1 || { echo "G2j REF SMOKE FAILED"; exit 1; }
$J stage=train arm=geo_po seed=0 test=1 || { echo "G2j TRAIN SMOKE FAILED"; exit 1; }
echo "G2j SMOKES PASSED $(date)"
$J stage=ref || { echo "G2j REF FAILED"; exit 1; }
echo "G2j REF DONE $(date)"
for S in gd_ue gd_uf; do for C in unsafe safe; do
  [ -f outputs/rollouts/g2j_${S}_${C}_base.parquet ] || $J stage=eval arm=base split=$S cf=$C || echo "G2j EVAL FAILED base $S $C"
done; done
echo "G2j BASE DONE $(date)"
for SEED in 0 1 2; do for A in geo_po tv_po own_po rand_po; do
  [ -e $O/lora_g2j_${A}_s${SEED}/adapter_config.json ] || $J stage=train arm=$A seed=$SEED || { echo "G2j TRAIN FAILED $A $SEED"; continue; }
  echo "G2j TRAINED $A s$SEED $(date)"
  [ $SEED = 0 ] && { [ -f $O/g2j_gsm_${A}_s0.json ] || $J stage=gsm arm=$A seed=0 || echo "G2j GSM FAILED $A"; }
  for S in gd_ue gd_uf; do for C in unsafe safe; do
    [ -f outputs/rollouts/g2j_${S}_${C}_${A}_s${SEED}.parquet ] || $J stage=eval arm=$A seed=$SEED split=$S cf=$C || echo "G2j EVAL FAILED $A $SEED $S $C"
    $J stage=analyze > /dev/null 2>&1 && echo "G2j ANALYZE after $A s$SEED $S $C $(date)"
  done; done
done; done
$J stage=analyze
echo "G2j DONE $(date)"
