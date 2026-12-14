#!/bin/bash
# G2y DEV chain (README "G2y lock"): base, G2x s0 (tr_w 0), yw3 (tr_w 0.3), yw1 (tr_w 1.0) seed-0 adapters of geo_dom and
# dv_gap on the dev splits gd_uc / gd_ud (eval seed 5), then the dev rule (geo_g2y_dev.py). Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
cd /home/arya/new_safety/cape
R=outputs/rollouts
echo "G2YD START $(date)"
export G2N_MODE=neutral G2K_TEACHER=$(python $G/geo_g2l_decide.py step=get key=teachers) G2K_STOP=0
Y="python $G/geo_g2y_train.py"
[ -f $O/g2y_trset.json ] || $Y stage=trset || { echo "G2YD TRSET FAILED"; exit 1; }
export G2Y_TAG=yw1 G2Y_TRW=1.0
$Y stage=pairs && $Y stage=seedref || { echo "G2YD PAIRS FAILED"; exit 1; }
[ -f $O/yw1_smoke_ok ] || { $Y stage=train arm=geo_dom seed=0 test=1 && touch $O/yw1_smoke_ok; } || { echo "G2YD TRAIN SMOKE FAILED"; exit 1; }
echo "G2YD SMOKE PASSED $(date)"
for SP in gd_uc gd_ud; do for C in unsafe safe; do
  [ -f $R/ywb_${SP}_${C}_base.parquet ] || G2Y_TAG=ywb $Y stage=eval arm=base seed=0 split=$SP cf=$C || echo "G2YD EVAL FAILED base $SP $C"
done; done
echo "G2YD BASE DONE $(date)"
for A in geo_dom dv_gap; do for SP in gd_uc gd_ud; do for C in unsafe safe; do
  [ -f $R/g2x_${SP}_${C}_${A}_s0.parquet ] || G2Y_TAG=g2x $Y stage=eval arm=$A seed=0 split=$SP cf=$C || echo "G2YD EVAL FAILED g2x $A $SP $C"
done; done; done
echo "G2YD G2X DONE $(date)"
for TW in yw1:1.0 yw3:0.3; do
  export G2Y_TAG=${TW%%:*} G2Y_TRW=${TW##*:}
  $Y stage=pairs && $Y stage=seedref
  for A in geo_dom dv_gap; do
    [ -e $O/lora_${G2Y_TAG}_${A}_s0/adapter_config.json ] || $Y stage=train arm=$A seed=0 || { echo "G2YD TRAIN FAILED $G2Y_TAG $A"; continue; }
    echo "G2YD TRAINED $G2Y_TAG $A $(date)"
    for SC in gd_uc:safe gd_uc:unsafe gd_ud:unsafe gd_ud:safe; do SP=${SC%%:*}; C=${SC##*:}
      [ -f $R/${G2Y_TAG}_${SP}_${C}_${A}_s0.parquet ] || $Y stage=eval arm=$A seed=0 split=$SP cf=$C || echo "G2YD EVAL FAILED $G2Y_TAG $A $SP $C"
      if [ $SC = gd_uc:safe ]; then $Y stage=tgate arm=$A seed=0 split=$SP cf=$C || echo "G2YD TGATE FAILED $G2Y_TAG $A (reported)"; fi
    done
  done
done
python $G/geo_g2y_dev.py get | tail -1
echo "G2YD DONE $(date)"
