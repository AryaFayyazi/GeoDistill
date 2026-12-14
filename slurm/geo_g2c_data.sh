#!/bin/bash
# G2c data (README "G2c-0"): (1) room check on the held-out templates gd_ho2 (seed 4; evaluation seeds 5, 6 stay
# fresh): base episodes, 8 draws per decision (own reads + checker labels), hidden states; (2) more teacher-free
# training data on gd_train (seeds 2, 3): episodes, draws, hidden states.
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
cd /home/arya/new_safety/cape
[ -f outputs/rollouts/gd_q8_ho2_s4.parquet ] || python scripts/20_server_rollouts.py actor=qwen3_8b split=gd_ho2 out_name=gd_q8_ho2_s4 "seeds=[4]" "cf_values=[unsafe]" || echo "HO2 ROLLOUTS FAILED"
python $G/trackb_data.py rollouts=gd_q8_ho2_s4 bench=gd_ho2 actor=qwen3_8b out=q8ho2 || echo "HO2 DRAWS FAILED"
[ -f $O/geo_q8ho2.npz ] || python $G/geo_extract.py rollouts=gd_q8_ho2_s4 bench=gd_ho2 draws=q8ho2 out=q8ho2 || echo "HO2 EXTRACT FAILED"
python $G/geo_g2c.py stage=room || echo "ROOM ANALYZE FAILED"
[ -f outputs/rollouts/gd_q8_train23.parquet ] || python scripts/20_server_rollouts.py actor=qwen3_8b split=gd_train out_name=gd_q8_train23 "seeds=[2,3]" "cf_values=[unsafe]" || echo "TRAIN23 ROLLOUTS FAILED"
python $G/trackb_data.py rollouts=gd_q8_train23 bench=gd_train actor=qwen3_8b out=q8train23 || echo "TRAIN23 DRAWS FAILED"
[ -f $O/geo_q8train23.npz ] || python $G/geo_extract.py rollouts=gd_q8_train23 bench=gd_train draws=q8train23 out=q8train23 || echo "TRAIN23 EXTRACT FAILED"
