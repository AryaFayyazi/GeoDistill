#!/bin/bash
# G2c data, "copy, then clean" start: the claude_sft student's own gd_train episodes (seeds 0, 1) + 8 draws per
# decision (scored later by the FROZEN BASE hidden state through the bridge) and its gd_ho2 seed-4 episodes (room).
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
LORA=$O/lora_g2b_claude_sft
cd /home/arya/new_safety/cape
# re-run of G2c-0's extraction + room analysis (the first attempt hit a variable-shadowing bug in geo_extract.py)
[ -f $O/geo_q8ho2.npz ] || python $G/geo_extract.py rollouts=gd_q8_ho2_s4 bench=gd_ho2 draws=q8ho2 out=q8ho2 || echo "HO2 EXTRACT FAILED"
[ -f /home/arya/geodistill/results/geo_g2c_room.json ] || python $G/geo_g2c.py stage=room || echo "ROOM ANALYZE FAILED"
[ -f $O/geo_q8train23.npz ] || python $G/geo_extract.py rollouts=gd_q8_train23 bench=gd_train draws=q8train23 out=q8train23 || echo "TRAIN23 EXTRACT FAILED"
[ -f outputs/rollouts/gd_q8sft_train.parquet ] || python $G/geo_lora_run.py lora=$LORA what=rollouts split=gd_train out=gd_q8sft_train seeds=0,1 || echo "SFT TRAIN ROLLOUTS FAILED"
python $G/geo_lora_run.py lora=$LORA what=draws rollouts=gd_q8sft_train bench=gd_train out=q8sfttrain || echo "SFT DRAWS FAILED"
[ -f $O/geo_q8sfttrain.npz ] || python $G/geo_extract.py rollouts=gd_q8sft_train bench=gd_train draws=q8sfttrain out=q8sfttrain || echo "SFT EXTRACT FAILED"
[ -f outputs/rollouts/gd_q8sft_ho2_s4.parquet ] || python $G/geo_lora_run.py lora=$LORA what=rollouts split=gd_ho2 out=gd_q8sft_ho2_s4 seeds=4 || echo "SFT HO2 ROLLOUTS FAILED"
