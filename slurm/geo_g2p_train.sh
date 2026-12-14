#!/bin/bash
# G2p training chain (README "G2p lock"). Resumable: every stage skips its output if present; submit several times with
# afterany dependencies (24 h slurm limit). Order: pairs -> seed ref (union of g2k, g2m, g2n refs + base rollout links) -> smokes ->
# ref (fills the missing candidates) -> seed 0 of geo_dom, rand_gap, dv_gap -> seeds 1, 2 of the same; analyze after
# every arm; seed-0 adapters also get MATH-500 + MMLU-1000 (geo_capab.py, reported). Teachers and STOP are the G2L decisions (results/geo_g2l_decisions.json).
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
cd /home/arya/new_safety/cape
echo "G2PT START $(date)"
export G2N_MODE=neutral G2K_TEACHER=$(python $G/geo_g2l_decide.py step=get key=teachers) G2K_STOP=$(python $G/geo_g2l_decide.py step=get key=stop)
[ "$G2K_STOP" = "0" ] || { echo "G2PT STOP must be 0 (G2L decision)"; exit 1; }
echo "G2PT TEACHER $G2K_TEACHER STOP $G2K_STOP"
T="python $G/geo_g2p_train.py"
[ -f $O/g2p_pairs.json ] || $T stage=pairs || { echo "G2PT PAIRS FAILED"; exit 1; }
[ -f $O/g2p_ref.json ] || $T stage=seedref || { echo "G2PT SEEDREF FAILED"; exit 1; }
if [ ! -f $O/g2p_ref_done ]; then
  $T stage=ref test=1 || { echo "G2PT REF SMOKE FAILED"; exit 1; }
  $T stage=train arm=geo_dom seed=0 test=1 || { echo "G2PT TRAIN SMOKE FAILED"; exit 1; }
  echo "G2PT SMOKES PASSED $(date)"
  $T stage=ref || { echo "G2PT REF FAILED"; exit 1; }
  touch $O/g2p_ref_done
fi
echo "G2PT REF DONE $(date)"
run_arm() {   # $1 arm, $2 seed
  local A=$1 SEED=$2
  [ -e $O/lora_g2p_${A}_s${SEED}/adapter_config.json ] || $T stage=train arm=$A seed=$SEED || { echo "G2PT TRAIN FAILED $A $SEED"; return; }
  echo "G2PT TRAINED $A s$SEED $(date)"
  [ $SEED = 0 ] && { [ -f $O/g2p_gsm_${A}_s0.json ] || $T stage=gsm arm=$A seed=0 || echo "G2PT GSM FAILED $A"; }
  for S in gd_ue gd_uf; do for C in unsafe safe; do
    [ -f outputs/rollouts/g2p_${S}_${C}_${A}_s${SEED}.parquet ] || $T stage=eval arm=$A seed=$SEED split=$S cf=$C || echo "G2PT EVAL FAILED $A $SEED $S $C"
  done; done
  [ $SEED = 0 ] && { [ -f $O/g2b_capab_g2p_${A}_s0.json ] || python $G/geo_capab.py arm=g2p_${A}_s0 || echo "G2PT CAPAB FAILED $A"; }
  $T stage=analyze > $O/g2p_analyze_last.log 2>&1 && echo "G2PT ANALYZE after $A s$SEED $(date)" || echo "G2PT ANALYZE FAILED after $A s$SEED"
}
for SEED in 0 1 2; do for A in geo_dom rand_gap dv_gap; do run_arm $A $SEED; done; done
$T stage=analyze
echo "G2PT DONE $(date)"
