#!/bin/bash
# GATE 3b (README): new-seed and shuffled-geometry students, fresh set from Qwen3-32B calls, answers, analysis.
set -uo pipefail
S=/home/arya/geodistill/scripts/tracka_train.py
FR=/home/arya/geodistill/scripts/tracka_fresh.py
O=/data/models/graybox_ws/outputs/geodistill
for st in q25_1p5b q3_1p7b; do
  for spec in "A3s 3400" "A1 3401" "A3 3401" "A3s 3401"; do
    set -- $spec; a=$1; sd=$2; t=$a; [ $sd = 3400 ] || t=${a}_seed$sd
    [ -f $O/trackA_${st}_${t}/train_log.json ] || python $S student=$st arm=$a seed=$sd || echo "TRAIN $st $t FAILED"
    [ -f $O/answers_trackA_${st}_${t}.npz ] || python $S stage=answer student=$st arm=$t || echo "ANSWER $st $t FAILED"
  done
done
[ -f /home/arya/new_safety/cape/outputs/rollouts/gd_q32_test_base.parquet ] || { echo "NO P4 BASE ROLLOUTS"; exit 1; }
[ -f $O/fresh_units.parquet ] || python $FR stage=units || { echo "FRESH UNITS FAILED"; exit 1; }
for m in llama70b q25_1p5b q3_1p7b; do
  [ -f $O/fresh_answers_$m.npz ] || python $FR stage=answers model=$m || echo "FRESH $m FAILED"
done
for st in q25_1p5b q3_1p7b; do
  for t in A1 A3 A3s A1_seed3401 A3_seed3401 A3s_seed3401; do
    [ -f $O/fresh_answers_trackA_${st}_${t}.npz ] || python $FR stage=answers model=trackA_${st}_${t} || echo "FRESH $st $t FAILED"
  done
done
python $FR stage=analyze || echo "GATE3B ANALYZE FAILED"
