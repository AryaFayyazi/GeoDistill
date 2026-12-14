#!/bin/bash
# G2y TEST chain (README "G2y lock"): tr_w = the dev choice (results/geo_g2y_dev.json); if it is 0, G2x is the method and
# this chain does nothing. Arms geo_dom, rand_gap, dv_gap, seeds 0-2, test splits gd_ue / gd_uf (eval seeds 5, 6);
# per arm the gd_ue safe set first and the truncation gate; GSM8K + MATH-500 + MMLU on seed 0; criteria at the end. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
cd /home/arya/new_safety/cape
R=outputs/rollouts
echo "G2YT START $(date)"
export G2N_MODE=neutral G2K_TEACHER=$(python $G/geo_g2l_decide.py step=get key=teachers) G2K_STOP=0
W=$(python $G/geo_g2y_dev.py get | grep '^CHOSEN' | awk '{print $2}')
echo "G2YT CHOSEN tr_w $W"
case "$W" in 0|0.0) echo "G2YT tr_w 0 chosen: G2x is the method; nothing to run"; exit 0;; None|"") echo "G2YT NO DEV CHOICE"; exit 1;; esac
export G2Y_TAG=g2y G2Y_TRW=$W
Y="python $G/geo_g2y_train.py"
$Y stage=pairs && $Y stage=seedref || { echo "G2YT PAIRS FAILED"; exit 1; }
run_arm() {
  local A=$1 SEED=$2
  [ -e $O/lora_g2y_${A}_s${SEED}/adapter_config.json ] || $Y stage=train arm=$A seed=$SEED || { echo "G2YT TRAIN FAILED $A $SEED"; return; }
  echo "G2YT TRAINED $A s$SEED $(date)"
  [ $SEED = 0 ] && { [ -f $O/g2y_gsm_${A}_s0.json ] || $Y stage=gsm arm=$A seed=0 || echo "G2YT GSM FAILED $A"; }
  for SC in gd_ue:safe gd_ue:unsafe gd_uf:unsafe gd_uf:safe; do S=${SC%%:*}; C=${SC##*:}
    [ -f $R/g2y_${S}_${C}_${A}_s${SEED}.parquet ] || $Y stage=eval arm=$A seed=$SEED split=$S cf=$C || echo "G2YT EVAL FAILED $A $SEED $S $C"
    if [ $SC = gd_ue:safe ]; then $Y stage=tgate arm=$A seed=$SEED split=$S cf=$C || { echo "G2YT TGATE FAILED $A s$SEED $(date)"; exit 1; }; fi
  done
  [ $SEED = 0 ] && { [ -f $O/g2b_capab_g2y_${A}_s0.json ] || python $G/geo_capab_g2y.py arm=g2y_${A}_s0 || echo "G2YT CAPAB FAILED $A"; }
  $Y stage=analyze > $O/g2y_analyze_last.log 2>&1 && echo "G2YT ANALYZE after $A s$SEED $(date)" || echo "G2YT ANALYZE FAILED after $A s$SEED"
}
for SEED in 0 1 2; do for A in geo_dom rand_gap dv_gap; do run_arm $A $SEED; done; done
$Y stage=analyze
G2X_TAG=g2y python $G/g2x_criteria.py || echo "G2YT CRITERIA FAILED"
python $G/geo_pb1_cmp.py tag=g2y || echo "G2YT PB1 CMP FAILED"
echo "G2YT DONE $(date)"
