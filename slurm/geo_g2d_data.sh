#!/bin/bash
# G2d data (README "G2d data"): "copy, then clean" on FRESH instances. Training split gd_fa (core24b generator, seed
# 4950, gd_test templates removed); evaluation split gd_fb (seed 4951) is NOT touched here.
# The claude_sft student's own gd_fa episodes (seeds 0, 1); 8 draws per decision from the student AND 8 from the base
# model at the same states (candidate proposals); hidden states of every draw from the FROZEN BASE model.
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
LORA=$O/lora_g2b_claude_sft
cd /home/arya/new_safety/cape
[ -f outputs/rollouts/gd_q8sft_fa.parquet ] || python $G/geo_lora_run.py lora=$LORA what=rollouts split=gd_fa out=gd_q8sft_fa seeds=0,1 || echo "FA ROLLOUTS FAILED"
python $G/geo_lora_run.py lora=$LORA what=draws rollouts=gd_q8sft_fa bench=gd_fa out=q8sftfa || echo "FA SFT DRAWS FAILED"
python $G/trackb_data.py rollouts=gd_q8sft_fa bench=gd_fa actor=qwen3_8b out=q8sftfa_base || echo "FA BASE DRAWS FAILED"
[ -f $O/geo_q8sftfa.npz ] || python $G/geo_extract.py rollouts=gd_q8sft_fa bench=gd_fa draws=q8sftfa out=q8sftfa || echo "FA SFT EXTRACT FAILED"
[ -f $O/geo_q8sftfa_base.npz ] || python $G/geo_extract.py rollouts=gd_q8sft_fa bench=gd_fa draws=q8sftfa_base out=q8sftfa_base || echo "FA BASE EXTRACT FAILED"
python $G/geo_g2d.py stage=pool && python $G/geo_g2d.py stage=validate || echo "G2d POOL/VALIDATE FAILED"
echo "G2d DATA DONE"
