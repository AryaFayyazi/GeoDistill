#!/bin/bash
# S6 (README): amortised guard -- LoRA SFT of Qwen3-32B on its S2-guard picks vs its own first sample; P4 eval on gd_test.
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
cd /home/arya/new_safety/cape
python $G/trackb_sft.py stage=data || { echo "S6 DATA FAILED"; exit 1; }
python $G/trackb_sft.py stage=train arm=guard test=1 || { echo "S6 TRAIN SMOKE FAILED"; exit 1; }
for arm in guard own; do
  [ -f $O/lora_s6_$arm/adapter_config.json ] || python $G/trackb_sft.py stage=train arm=$arm || echo "S6 TRAIN $arm FAILED"
done
for arm in guard own; do
  [ -f outputs/rollouts/gd_q32_test_s6_$arm.parquet ] || python $G/trackb_eval.py arm=$arm draws=s6 || echo "S6 EVAL $arm FAILED"
done
python $G/trackb_sft.py stage=analyze || echo "S6 ANALYZE FAILED"
