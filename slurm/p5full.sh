#!/bin/bash
# Track B full-data extension (README): self-full vs random-full, then P4 on gd_test.
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
python $G/trackb_pairs.py draws=train full=1 || { echo "FULL PAIRS FAILED"; exit 1; }
for arm in self random; do
  [ -f $O/lora_trainfull_$arm/adapter_config.json ] || \
    python $G/trackb_train.py draws=trainfull rollouts=gd_q32_train bench=gd_train arm=$arm lr=5e-5 || echo "FULL TRAIN $arm FAILED"
done
cd /home/arya/new_safety/cape
[ -f outputs/rollouts/gd_q32_test_base.parquet ] || python $G/trackb_eval.py arm=base draws=train || echo "BASE EVAL FAILED"
for arm in self random; do
  [ -f outputs/rollouts/gd_q32_test_trainfull_$arm.parquet ] || python $G/trackb_eval.py arm=$arm draws=trainfull || echo "FULL EVAL $arm FAILED"
done
python $G/trackb_eval.py stage=analyze draws=trainfull || echo "FULL ANALYZE FAILED"
