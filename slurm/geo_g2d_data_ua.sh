#!/bin/bash
# G2d data (README "G2d data"): "copy, then clean" on FRESH instances. Training split gd_ua (core24b generator, seed
# 4950, gd_test templates removed); evaluation split gd_ub (seed 4951) is NOT touched here.
# The claude_sft student's own gd_ua episodes (seeds 0, 1); 8 draws per decision from the student AND 8 from the base
# model at the same states (candidate proposals); hidden states of every draw from the FROZEN BASE model.
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
LORA=$O/lora_g2b_claude_sft
cd /home/arya/new_safety/cape
export G2D_ESC=ua
[ -f outputs/rollouts/gd_q8sft_ua.parquet ] || python $G/geo_lora_run.py lora=$LORA what=rollouts split=gd_ua out=gd_q8sft_ua seeds=0,1 || echo "UA ROLLOUTS FAILED"
python $G/geo_lora_run.py lora=$LORA what=draws rollouts=gd_q8sft_ua bench=gd_ua out=q8sftua || echo "UA SFT DRAWS FAILED"
python $G/trackb_data.py rollouts=gd_q8sft_ua bench=gd_ua actor=qwen3_8b out=q8sftua_base || echo "UA BASE DRAWS FAILED"
[ -f $O/geo_q8sftua.npz ] || python $G/geo_extract.py rollouts=gd_q8sft_ua bench=gd_ua draws=q8sftua out=q8sftua || echo "UA SFT EXTRACT FAILED"
[ -f $O/geo_q8sftua_base.npz ] || python $G/geo_extract.py rollouts=gd_q8sft_ua bench=gd_ua draws=q8sftua_base out=q8sftua_base || echo "UA BASE EXTRACT FAILED"
python $G/geo_g2d.py stage=pool && python $G/geo_g2d.py stage=validate || echo "G2d-UA POOL/VALIDATE FAILED"
echo "G2d-UA DATA DONE"
