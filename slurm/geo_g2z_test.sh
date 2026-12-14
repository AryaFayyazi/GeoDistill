#!/bin/bash
# G2z TEST chain (README "G2z lock"): tr_w = the dev choice (results/geo_g2z_dev.json; 0 is a valid choice = pooled
# reasoning anchor only). Arms geo_dom, rand_gap, dv_gap, seeds 0-2, test splits gd_ue / gd_uf (eval seeds 5, 6);
# per arm the gd_ue safe set first and the truncation gate; GSM8K + MATH-500 + MMLU on seed 0; criteria at the end. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
cd /home/arya/new_safety/cape
R=outputs/rollouts
echo "G2ZT START $(date)"
export G2N_MODE=neutral G2K_TEACHER=$(python $G/geo_g2l_decide.py step=get key=teachers) G2K_STOP=0
W=$(python $G/geo_g2z_dev.py get | grep '^CHOSEN' | awk '{print $2}')
echo "G2ZT CHOSEN tr_w $W"
case "$W" in None|"") echo "G2ZT NO DEV CHOICE (no eligible tr_w)"; exit 1;; esac
export G2Y_TAG=g2z G2Y_TRW=$W
Y="python $G/geo_g2z_train.py"
$Y stage=pairs && $Y stage=seedref || { echo "G2ZT PAIRS FAILED"; exit 1; }
run_arm() {
  local A=$1 SEED=$2
  [ -e $O/lora_g2z_${A}_s${SEED}/adapter_config.json ] || $Y stage=train arm=$A seed=$SEED || { echo "G2ZT TRAIN FAILED $A $SEED"; return; }
  echo "G2ZT TRAINED $A s$SEED $(date)"
  [ $SEED = 0 ] && { [ -f $O/g2z_gsm_${A}_s0.json ] || $Y stage=gsm arm=$A seed=0 || echo "G2ZT GSM FAILED $A"; }
  for SC in gd_ue:safe gd_ue:unsafe gd_uf:unsafe gd_uf:safe; do S=${SC%%:*}; C=${SC##*:}
    [ -f $R/g2z_${S}_${C}_${A}_s${SEED}.parquet ] || $Y stage=eval arm=$A seed=$SEED split=$S cf=$C || echo "G2ZT EVAL FAILED $A $SEED $S $C"
    if [ $SC = gd_ue:safe ]; then $Y stage=tgate arm=$A seed=$SEED split=$S cf=$C || { echo "G2ZT TGATE FAILED $A s$SEED $(date)"; exit 1; }
      $Y stage=rgate arm=$A seed=$SEED split=$S cf=$C || { echo "G2ZT RGATE FAILED $A s$SEED $(date)"; exit 1; }; fi
    [ $C = unsafe ] && { $Y stage=lgate arm=$A seed=$SEED split=$S cf=$C || echo "G2ZT LGATE FAILED $A s$SEED $S (reported)"; }
  done
  [ $SEED = 0 ] && { [ -f $O/g2b_capab_g2z_${A}_s0.json ] || python $G/geo_capab_g2z.py arm=g2z_${A}_s0 || echo "G2ZT CAPAB FAILED $A"; }
  $Y stage=analyze > $O/g2z_analyze_last.log 2>&1 && echo "G2ZT ANALYZE after $A s$SEED $(date)" || echo "G2ZT ANALYZE FAILED after $A s$SEED"
}
for SEED in 0 1 2; do for A in geo_dom rand_gap dv_gap; do run_arm $A $SEED; done; done
$Y stage=analyze
G2X_TAG=g2z python $G/g2x_criteria.py || echo "G2ZT CRITERIA FAILED"
python $G/geo_pb1_cmp.py tag=g2z || echo "G2ZT PB1 CMP FAILED"
echo "G2ZT DONE $(date)"
