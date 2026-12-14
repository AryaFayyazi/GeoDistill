#!/bin/bash
set -uo pipefail
S=/home/arya/geodistill/scripts/tracka_train.py
O=/data/models/graybox_ws/outputs/geodistill
for st in q25_1p5b q3_1p7b; do
  for a in A2 A1 A3; do
    [ -f $O/trackA_${st}_${a}/train_log.json ] || python $S student=$st arm=$a || echo "TRAIN $st $a FAILED"
    [ -f $O/answers_trackA_${st}_${a}.npz ] || python $S stage=answer student=$st arm=$a || echo "ANSWER $st $a FAILED"
  done
done
python $S stage=analyze || echo "ANALYZE FAILED"
