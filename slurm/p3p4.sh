#!/bin/bash
# Track B P2 -> P3 -> P4 (README "Track B training pilot"); each step tolerant so later arms still run.
set -uo pipefail
G=/home/arya/geodistill/scripts
python $G/trackb_pairs.py draws=train || { echo "P2 PAIRS FAILED"; exit 1; }
for arm in self random oracle; do
  [ -f /data/models/graybox_ws/outputs/geodistill/lora_train_$arm/adapter_config.json ] || \
    python $G/trackb_train.py draws=train rollouts=gd_q32_train bench=gd_train arm=$arm || echo "P3 TRAIN $arm FAILED"
done
cd /home/arya/new_safety/cape
for arm in base self random oracle; do
  N=$([ $arm = base ] && echo gd_q32_test_base || echo gd_q32_test_train_$arm)
  [ -f outputs/rollouts/$N.parquet ] || python $G/trackb_eval.py arm=$arm draws=train || echo "P4 EVAL $arm FAILED"
done
python $G/trackb_eval.py stage=analyze draws=train || echo "P4 ANALYZE FAILED"
