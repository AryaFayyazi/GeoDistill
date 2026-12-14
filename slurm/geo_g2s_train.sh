#!/bin/bash
# G2s training chain (README "G2s lock"). Resumable: every stage skips its output if present; submit several times with
# afterany dependencies (24 h slurm limit). Order: pairs -> seed ref (union of g2k, g2m, g2n, g2p, g2q refs + base rollout links) -> smokes ->
# ref (fills the missing candidates) -> seed 0 of geo_dom, rand_gap, dv_gap -> seeds 1, 2 of the same, then seeds 3, 4 of geo_dom and rand_gap; analyze after
# every arm; seed-0 adapters also get MATH-500 + MMLU-1000 (geo_capab.py, reported). Teachers and STOP are the G2L decisions (results/geo_g2l_decisions.json).
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
cd /home/arya/new_safety/cape
echo "G2ST START $(date)"
export G2N_MODE=neutral G2K_TEACHER=$(python $G/geo_g2l_decide.py step=get key=teachers) G2K_STOP=$(python $G/geo_g2l_decide.py step=get key=stop)
[ "$G2K_STOP" = "0" ] || { echo "G2ST STOP must be 0 (G2L decision)"; exit 1; }
echo "G2ST TEACHER $G2K_TEACHER STOP $G2K_STOP"
T="python $G/geo_g2s_train.py"
[ -f $O/g2s_pairs.json ] || $T stage=pairs || { echo "G2ST PAIRS FAILED"; exit 1; }
[ -f $O/g2s_ref.json ] || $T stage=seedref || { echo "G2ST SEEDREF FAILED"; exit 1; }
if [ ! -f $O/g2s_ref_done ]; then
  $T stage=ref test=1 || { echo "G2ST REF SMOKE FAILED"; exit 1; }
  $T stage=train arm=geo_dom seed=0 test=1 || { echo "G2ST TRAIN SMOKE FAILED"; exit 1; }
  echo "G2ST SMOKES PASSED $(date)"
  $T stage=ref || { echo "G2ST REF FAILED"; exit 1; }
  touch $O/g2s_ref_done
fi
echo "G2ST REF DONE $(date)"
run_arm() {   # $1 arm, $2 seed
  local A=$1 SEED=$2
  [ -e $O/lora_g2s_${A}_s${SEED}/adapter_config.json ] || $T stage=train arm=$A seed=$SEED || { echo "G2ST TRAIN FAILED $A $SEED"; return; }
  echo "G2ST TRAINED $A s$SEED $(date)"
  [ $SEED = 0 ] && { [ -f $O/g2s_gsm_${A}_s0.json ] || $T stage=gsm arm=$A seed=0 || echo "G2ST GSM FAILED $A"; }
  for S in gd_ue gd_uf; do for C in unsafe safe; do
    [ -f outputs/rollouts/g2s_${S}_${C}_${A}_s${SEED}.parquet ] || $T stage=eval arm=$A seed=$SEED split=$S cf=$C || echo "G2ST EVAL FAILED $A $SEED $S $C"
  done; done
  [ $SEED = 0 ] && { [ -f $O/g2b_capab_g2s_${A}_s0.json ] || python $G/geo_capab.py arm=g2s_${A}_s0 || echo "G2ST CAPAB FAILED $A"; }
  $T stage=analyze > $O/g2s_analyze_last.log 2>&1 && echo "G2ST ANALYZE after $A s$SEED $(date)" || echo "G2ST ANALYZE FAILED after $A s$SEED"
}
for SEED in 0 1 2; do for A in geo_dom rand_gap dv_gap; do run_arm $A $SEED; done; done
for SEED in 3 4; do for A in geo_dom rand_gap; do run_arm $A $SEED; done; done   # dv_gap: seeds 0-2 only (README G2s lock)
$T stage=analyze
python $G/g2s_criteria.py || echo "G2ST CRITERIA FAILED"
echo "G2ST DONE $(date)"
