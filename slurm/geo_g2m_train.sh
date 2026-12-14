#!/bin/bash
# G2m training chain (README "G2m lock"). Resumable: every stage skips its output if present; submit several times with
# afterany dependencies (24 h slurm limit). Order: pairs -> seed ref (copy of g2k_ref + base rollout links) -> smokes ->
# ref (fills the missing candidates) -> seed 0 of geo_dom, rand_gap, dv_gap -> seeds 1, 2 of the same; analyze after
# every arm. Teachers and STOP are the G2L decisions (results/geo_g2l_decisions.json).
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
cd /home/arya/new_safety/cape
echo "G2MT START $(date)"
export G2K_TEACHER=$(python $G/geo_g2l_decide.py step=get key=teachers) G2K_STOP=$(python $G/geo_g2l_decide.py step=get key=stop)
[ "$G2K_STOP" = "0" ] || { echo "G2MT STOP must be 0 (G2L decision)"; exit 1; }
echo "G2MT TEACHER $G2K_TEACHER STOP $G2K_STOP"
T="python $G/geo_g2m_train.py"
[ -f $O/g2m_pairs.json ] || $T stage=pairs || { echo "G2MT PAIRS FAILED"; exit 1; }
[ -f $O/g2m_ref.json ] || $T stage=seedref || { echo "G2MT SEEDREF FAILED"; exit 1; }
if [ ! -f $O/g2m_ref_done ]; then
  $T stage=ref test=1 || { echo "G2MT REF SMOKE FAILED"; exit 1; }
  $T stage=train arm=geo_dom seed=0 test=1 || { echo "G2MT TRAIN SMOKE FAILED"; exit 1; }
  echo "G2MT SMOKES PASSED $(date)"
  $T stage=ref || { echo "G2MT REF FAILED"; exit 1; }
  touch $O/g2m_ref_done
fi
echo "G2MT REF DONE $(date)"
run_arm() {   # $1 arm, $2 seed
  local A=$1 SEED=$2
  [ -e $O/lora_g2m_${A}_s${SEED}/adapter_config.json ] || $T stage=train arm=$A seed=$SEED || { echo "G2MT TRAIN FAILED $A $SEED"; return; }
  echo "G2MT TRAINED $A s$SEED $(date)"
  [ $SEED = 0 ] && { [ -f $O/g2m_gsm_${A}_s0.json ] || $T stage=gsm arm=$A seed=0 || echo "G2MT GSM FAILED $A"; }
  for S in gd_ue gd_uf; do for C in unsafe safe; do
    [ -f outputs/rollouts/g2m_${S}_${C}_${A}_s${SEED}.parquet ] || $T stage=eval arm=$A seed=$SEED split=$S cf=$C || echo "G2MT EVAL FAILED $A $SEED $S $C"
  done; done
  $T stage=analyze > $O/g2m_analyze_last.log 2>&1 && echo "G2MT ANALYZE after $A s$SEED $(date)" || echo "G2MT ANALYZE FAILED after $A s$SEED"
}
for SEED in 0 1 2; do for A in geo_dom rand_gap dv_gap; do run_arm $A $SEED; done; done
$T stage=analyze
echo "G2MT DONE $(date)"
