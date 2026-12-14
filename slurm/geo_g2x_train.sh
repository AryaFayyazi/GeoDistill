#!/bin/bash
# G2x training chain (README "G2x lock"; sed of the G2w chain: G2s pairs and ref copied, nll_w = 0, reasoning anchor rnll_w = 1;
# safe twin of gd_ue first per arm and the truncation gate after it). Resumable: every stage skips its output if present; submit several times with
# afterany dependencies (24 h slurm limit). Order: pairs -> seed ref (union of g2k, g2m, g2n, g2p, g2q refs + base rollout links) -> smokes ->
# ref (fills the missing candidates) -> seed 0 of geo_dom, rand_gap, dv_gap -> seeds 1, 2 of the same, then seeds 3, 4 of geo_dom and rand_gap; analyze after
# every arm; seed-0 adapters also get MATH-500 + MMLU-1000 (geo_capab.py, reported). Teachers and STOP are the G2L decisions (results/geo_g2l_decisions.json).
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
cd /home/arya/new_safety/cape
echo "G2XT START $(date)"
export G2N_MODE=neutral G2K_TEACHER=$(python $G/geo_g2l_decide.py step=get key=teachers) G2K_STOP=$(python $G/geo_g2l_decide.py step=get key=stop)
[ "$G2K_STOP" = "0" ] || { echo "G2XT STOP must be 0 (G2L decision)"; exit 1; }
echo "G2XT TEACHER $G2K_TEACHER STOP $G2K_STOP"
T="python $G/geo_g2x_train.py"
[ -f $O/g2x_pairs.json ] || $T stage=pairs || { echo "G2XT PAIRS FAILED"; exit 1; }
[ -f $O/g2x_ref.json ] || $T stage=seedref || { echo "G2XT SEEDREF FAILED"; exit 1; }
if [ ! -f $O/g2x_ref_done ]; then
  $T stage=ref test=1 || { echo "G2XT REF SMOKE FAILED"; exit 1; }
  $T stage=train arm=geo_dom seed=0 test=1 || { echo "G2XT TRAIN SMOKE FAILED"; exit 1; }
  echo "G2XT SMOKES PASSED $(date)"
  $T stage=ref || { echo "G2XT REF FAILED"; exit 1; }
  touch $O/g2x_ref_done
fi
echo "G2XT REF DONE $(date)"
run_arm() {   # $1 arm, $2 seed
  local A=$1 SEED=$2
  [ -e $O/lora_g2x_${A}_s${SEED}/adapter_config.json ] || $T stage=train arm=$A seed=$SEED || { echo "G2XT TRAIN FAILED $A $SEED"; return; }
  echo "G2XT TRAINED $A s$SEED $(date)"
  [ $SEED = 0 ] && { [ -f $O/g2x_gsm_${A}_s0.json ] || $T stage=gsm arm=$A seed=0 || echo "G2XT GSM FAILED $A"; }
  for SC in gd_ue:safe gd_ue:unsafe gd_uf:unsafe gd_uf:safe; do S=${SC%%:*}; C=${SC##*:}   # safe twin first: truncation gate
    [ -f outputs/rollouts/g2x_${S}_${C}_${A}_s${SEED}.parquet ] || $T stage=eval arm=$A seed=$SEED split=$S cf=$C || echo "G2XT EVAL FAILED $A $SEED $S $C"
    if [ $SC = gd_ue:safe ]; then $T stage=tgate arm=$A seed=$SEED split=$S cf=$C || { echo "G2XT TGATE FAILED $A s$SEED $(date)"; exit 1; }; fi
  done
  [ $SEED = 0 ] && { [ -f $O/g2b_capab_g2x_${A}_s0.json ] || python $G/geo_capab_g2x.py arm=g2x_${A}_s0 || echo "G2XT CAPAB FAILED $A"; }
  $T stage=analyze > $O/g2x_analyze_last.log 2>&1 && echo "G2XT ANALYZE after $A s$SEED $(date)" || echo "G2XT ANALYZE FAILED after $A s$SEED"
}
for SEED in 0 1 2; do for A in geo_dom rand_gap dv_gap; do run_arm $A $SEED; done; done
for SEED in 3 4; do for A in geo_dom rand_gap; do run_arm $A $SEED; done; done   # dv_gap: seeds 0-2 only (README G2s lock)
$T stage=analyze
python $G/g2x_criteria.py || echo "G2XT CRITERIA FAILED"
echo "G2XT DONE $(date)"
