#!/bin/bash
# G2z DEV chain (README "G2z lock"): seed-0 adapters of geo_dom and dv_gap with token-pooled anchors at tr_w 0 (zw0),
# 1.0 (zw1), 0.3 (zw3), on the dev splits gd_uc / gd_ud (eval seed 5; base = the G2y dev base runs, tag ywb).
# Early stop: if the FIRST adapter (zw0 geo_dom) fails RGATE on gd_uc safe, the pooled anchor did not fix the reasoning
# collapse -> exit 1 (diagnose before more GPU). Other gates are reported and used by the dev rule. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
cd /home/arya/new_safety/cape
R=outputs/rollouts
echo "G2ZD START $(date)"
export G2N_MODE=neutral G2K_TEACHER=$(python $G/geo_g2l_decide.py step=get key=teachers) G2K_STOP=0
Z="python $G/geo_g2z_train.py"
export G2Y_TAG=zw0 G2Y_TRW=0.0
$Z stage=pairs && $Z stage=seedref || { echo "G2ZD PAIRS FAILED"; exit 1; }
[ -f $O/zw0_smoke_ok ] || { G2Y_TAG=zw1 G2Y_TRW=1.0 $Z stage=pairs && G2Y_TAG=zw1 G2Y_TRW=1.0 $Z stage=seedref && G2Y_TAG=zw1 G2Y_TRW=1.0 $Z stage=train arm=geo_dom seed=0 test=1 && touch $O/zw0_smoke_ok; } || { echo "G2ZD TRAIN SMOKE FAILED"; exit 1; }
echo "G2ZD SMOKE PASSED $(date)"
FIRST=1
for TW in zw0:0.0 zw1:1.0 zw3:0.3; do
  export G2Y_TAG=${TW%%:*} G2Y_TRW=${TW##*:}
  $Z stage=pairs && $Z stage=seedref
  for A in geo_dom dv_gap; do
    [ -e $O/lora_${G2Y_TAG}_${A}_s0/adapter_config.json ] || $Z stage=train arm=$A seed=0 || { echo "G2ZD TRAIN FAILED $G2Y_TAG $A"; continue; }
    echo "G2ZD TRAINED $G2Y_TAG $A $(date)"
    for SC in gd_uc:safe gd_uc:unsafe gd_ud:unsafe gd_ud:safe; do SP=${SC%%:*}; C=${SC##*:}
      [ -f $R/${G2Y_TAG}_${SP}_${C}_${A}_s0.parquet ] || $Z stage=eval arm=$A seed=0 split=$SP cf=$C || echo "G2ZD EVAL FAILED $G2Y_TAG $A $SP $C"
      $Z stage=rgate arm=$A seed=0 split=$SP cf=$C; RG=$?
      $Z stage=lgate arm=$A seed=0 split=$SP cf=$C
      if [ $SC = gd_uc:safe ]; then $Z stage=tgate arm=$A seed=0 split=$SP cf=$C
        if [ $FIRST = 1 ] && [ $RG != 0 ]; then echo "G2ZD EARLY STOP: first adapter fails RGATE $(date)"; exit 1; fi
        FIRST=0
      fi
    done
  done
done
python $G/geo_g2z_dev.py get | tail -1
echo "G2ZD DONE $(date)"
