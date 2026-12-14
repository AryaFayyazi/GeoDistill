#!/bin/bash
# GATE 3c (README): exact read of the Track A students on the original test, F, and (if its data exist) F2.
set -uo pipefail
X=/home/arya/geodistill/scripts/tracka_exact.py
FR=/home/arya/geodistill/scripts/tracka_fresh.py
O=/data/models/graybox_ws/outputs/geodistill
MODELS=""
for st in q25_1p5b q3_1p7b; do
  MODELS="$MODELS $st trackA_${st}_A2"
  for t in A1 A3 A3s A1_seed3401 A3_seed3401 A3s_seed3401; do MODELS="$MODELS trackA_${st}_$t"; done
done
SETS="test F"
if [ -f $O/draws_q8train.jsonl ]; then
  [ -f $O/fresh2_units.parquet ] || python $FR fresh=2 stage=units || echo "F2 UNITS FAILED"
  [ -f $O/fresh2_answers_llama70b.npz ] || python $FR fresh=2 stage=answers model=llama70b || echo "F2 TEACHER FAILED"
  [ -f $O/fresh2_units.parquet ] && SETS="F2 test F"
else
  echo "NO draws_q8train.jsonl: F2 skipped"
fi
for s in $SETS; do
  for m in $MODELS; do
    [ -f $O/exact_${s}_${m}.npz ] || python $X stage=read model=$m set=$s || echo "EXACT $s $m FAILED"
  done
done
python $X stage=analyze || echo "GATE3C ANALYZE FAILED"
