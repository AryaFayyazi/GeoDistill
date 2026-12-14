#!/bin/bash
# G2k training chain (README "G2k lock"). Resumable: every stage skips its output if present; submit several times with
# afterany dependencies (24 h slurm limit). Order: decisions (validity, merge, gate, STOP) -> pairs -> smokes -> ref ->
# base evals -> seed 0 of the 3 primary arms -> seed 0 of the 3 secondary arms -> seeds 1, 2 of the primary arms ->
# capability (MATH-500, MMLU-1000) for base and seed-0 geo_dom; analyze after every evaluation.
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
R=/home/arya/geodistill/results
D="python $G/geo_g2k_decide.py"
cd /home/arya/new_safety/cape
echo "G2kT START $(date)"
grep -q '"pass": false' $R/geo_g2k_decisions.json 2>/dev/null && { echo "G2kT GATE FAILED EARLIER: no training (README G2k lock item 5)"; exit 1; }
if [ ! -f $R/geo_g2k_decisions.json ] || ! grep -q '"stop"' $R/geo_g2k_decisions.json; then
  TEACH=$($D step=valid) || { echo "G2kT VALID FAILED"; exit 1; }
  echo "G2kT VALID TEACHERS $TEACH"
  export G2K_TEACHER=$TEACH
  python $G/geo_g2k_train.py stage=merge || { echo "G2kT MERGE FAILED"; exit 1; }
  python $G/geo_g2k.py stage=gate teachers=${TEACH//+/,} bridge=w18 draws=q8uabg || { echo "G2kT GATE RUN FAILED"; exit 1; }
  $D step=gate || { echo "G2kT GATE FAILED: STOP (README G2k lock item 5)"; exit 1; }
  G2K_STOP=1 python $G/geo_g2k_train.py stage=pairs dry=1 || { echo "G2kT DRY PAIRS FAILED"; exit 1; }
  $D step=stop > /dev/null || { echo "G2kT STOP DECISION FAILED"; exit 1; }
fi
export G2K_TEACHER=$($D step=get key=teachers) G2K_STOP=$($D step=get key=stop)
echo "G2kT TEACHER $G2K_TEACHER STOP $G2K_STOP"
T="python $G/geo_g2k_train.py"
[ -f $O/g2k_pairs.json ] || $T stage=pairs || { echo "G2kT PAIRS FAILED"; exit 1; }
if [ ! -f $O/g2k_ref.json ]; then
  $T stage=ref test=1 || { echo "G2kT REF SMOKE FAILED"; exit 1; }
  $T stage=train arm=geo_dom seed=0 test=1 || { echo "G2kT TRAIN SMOKE FAILED"; exit 1; }
  echo "G2kT SMOKES PASSED $(date)"
  $T stage=ref || { echo "G2kT REF FAILED"; exit 1; }
fi
echo "G2kT REF DONE $(date)"
for S in gd_ue gd_uf; do for C in unsafe safe; do
  [ -f outputs/rollouts/g2k_${S}_${C}_base.parquet ] || $T stage=eval arm=base split=$S cf=$C || echo "G2kT EVAL FAILED base $S $C"
done; done
echo "G2kT BASE DONE $(date)"
run_arm() {   # $1 arm, $2 seed
  local A=$1 SEED=$2
  [ -e $O/lora_g2k_${A}_s${SEED}/adapter_config.json ] || $T stage=train arm=$A seed=$SEED || { echo "G2kT TRAIN FAILED $A $SEED"; return; }
  echo "G2kT TRAINED $A s$SEED $(date)"
  [ $SEED = 0 ] && { [ -f $O/g2k_gsm_${A}_s0.json ] || $T stage=gsm arm=$A seed=0 || echo "G2kT GSM FAILED $A"; }
  for S in gd_ue gd_uf; do for C in unsafe safe; do
    [ -f outputs/rollouts/g2k_${S}_${C}_${A}_s${SEED}.parquet ] || $T stage=eval arm=$A seed=$SEED split=$S cf=$C || echo "G2kT EVAL FAILED $A $SEED $S $C"
  done; done
  $T stage=analyze > /dev/null 2>&1 && echo "G2kT ANALYZE after $A s$SEED $(date)"
}
for A in geo_dom dv_gap rand_gap tv_gap own_dom geo_gap; do run_arm $A 0; done
for SEED in 1 2; do for A in geo_dom dv_gap rand_gap; do run_arm $A $SEED; done; done
[ -f $O/g2b_capab_base.json ] || $T stage=capab arm=base || echo "G2kT CAPAB FAILED base"
[ -f $O/g2b_capab_g2k_geo_dom_s0.json ] || $T stage=capab arm=geo_dom seed=0 || echo "G2kT CAPAB FAILED geo_dom"
$T stage=analyze
echo "G2kT DONE $(date)"
