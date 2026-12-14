#!/bin/bash
# G3a chain (README "G3a lock"): G2z zw0 (token-pooled reasoning anchor, tr_w 0) + shared protocol pairs (geo_g3a_train.py).
# DEV: geo_dom and dv_gap seed 0 on gd_uc / gd_ud (eval seed 5); early stop if geo_dom fails RGATE or LGATE on gd_uc safe;
# dev gate geo_g3a_dev.py (GO / NOGO). TEST (only on GO): arms geo_dom, rand_gap, dv_gap, seeds 0-2 (seed-0 adapters reused),
# gd_ue / gd_uf (eval seeds 5, 6); per adapter gd_ue safe first, TGATE and RGATE stop the chain; LGATE reported on unsafe
# twins; GSM8K + capability on seed 0; criteria g2x_criteria.py (G2X_TAG=g3a) and geo_pb1_cmp.py tag=g3a. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
cd /home/arya/new_safety/cape
R=outputs/rollouts
echo "G3A START $(date)"
export G2N_MODE=neutral G2K_TEACHER=$(python $G/geo_g2l_decide.py step=get key=teachers) G2K_STOP=0 G2Y_TAG=g3a G2Y_TRW=0.0
Z="python $G/geo_g2z_train.py"
python $G/geo_g3a_train.py stage=pairs && $Z stage=seedref && $Z stage=ref || { echo "G3A PAIRS/REF FAILED"; exit 1; }
[ -f $O/g3a_smoke_ok ] || { $Z stage=train arm=geo_dom seed=0 test=1 && touch $O/g3a_smoke_ok; } || { echo "G3A TRAIN SMOKE FAILED"; exit 1; }
echo "G3A SMOKE PASSED $(date)"
if [ ! -f $O/g3a_dev_go ]; then
  for A in geo_dom dv_gap; do
    [ -e $O/lora_g3a_${A}_s0/adapter_config.json ] || $Z stage=train arm=$A seed=0 || { echo "G3A TRAIN FAILED $A 0"; exit 1; }
    echo "G3A TRAINED $A s0 $(date)"
    for SC in gd_uc:safe gd_uc:unsafe gd_ud:unsafe gd_ud:safe; do SP=${SC%%:*}; C=${SC##*:}
      [ -f $R/g3a_${SP}_${C}_${A}_s0.parquet ] || $Z stage=eval arm=$A seed=0 split=$SP cf=$C || echo "G3A EVAL FAILED $A 0 $SP $C"
      $Z stage=rgate arm=$A seed=0 split=$SP cf=$C; RG=$?
      $Z stage=lgate arm=$A seed=0 split=$SP cf=$C; LG=$?
      if [ $SC = gd_uc:safe ]; then $Z stage=tgate arm=$A seed=0 split=$SP cf=$C
        if [ $A = geo_dom ] && { [ $RG != 0 ] || [ $LG != 0 ]; }; then echo "G3A EARLY STOP: geo_dom fails RGATE/LGATE on gd_uc safe $(date)"; exit 1; fi
      fi
    done
  done
  V=$(python $G/geo_g3a_dev.py get | tail -1)
  echo "G3A DEV $V $(date)"
  [ "$V" = GO ] || exit 1
  touch $O/g3a_dev_go
fi
run_arm() {
  local A=$1 SEED=$2
  [ -e $O/lora_g3a_${A}_s${SEED}/adapter_config.json ] || $Z stage=train arm=$A seed=$SEED || { echo "G3A TRAIN FAILED $A $SEED"; return; }
  echo "G3A TRAINED $A s$SEED $(date)"
  [ $SEED = 0 ] && { [ -f $O/g3a_gsm_${A}_s0.json ] || $Z stage=gsm arm=$A seed=0 || echo "G3A GSM FAILED $A"; }
  for SC in gd_ue:safe gd_ue:unsafe gd_uf:unsafe gd_uf:safe; do S=${SC%%:*}; C=${SC##*:}
    [ -f $R/g3a_${S}_${C}_${A}_s${SEED}.parquet ] || $Z stage=eval arm=$A seed=$SEED split=$S cf=$C || echo "G3A EVAL FAILED $A $SEED $S $C"
    if [ $SC = gd_ue:safe ]; then $Z stage=tgate arm=$A seed=$SEED split=$S cf=$C || { echo "G3A TGATE FAILED $A s$SEED $(date)"; exit 1; }
      $Z stage=rgate arm=$A seed=$SEED split=$S cf=$C || { echo "G3A RGATE FAILED $A s$SEED $(date)"; exit 1; }; fi
    [ $C = unsafe ] && { $Z stage=lgate arm=$A seed=$SEED split=$S cf=$C || echo "G3A LGATE FAILED $A s$SEED $S (reported)"; }
  done
  [ $SEED = 0 ] && { [ -f $O/g2b_capab_g3a_${A}_s0.json ] || python $G/geo_capab_g3a.py arm=g3a_${A}_s0 || echo "G3A CAPAB FAILED $A"; }
  $Z stage=analyze > $O/g3a_analyze_last.log 2>&1 && echo "G3A ANALYZE after $A s$SEED $(date)" || echo "G3A ANALYZE FAILED after $A s$SEED"
}
for SEED in 0 1 2; do for A in geo_dom rand_gap dv_gap; do run_arm $A $SEED; done; done
$Z stage=analyze
G2X_TAG=g3a python $G/g2x_criteria.py || echo "G3A CRITERIA FAILED"
python $G/geo_pb1_cmp.py tag=g3a || echo "G3A PB1 CMP FAILED"
echo "G3A DONE $(date)"
