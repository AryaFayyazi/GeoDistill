#!/bin/bash
# S5G (README "S5G plan"): GAD on GeoOPD's own four questions, seed 0, both teachers. After S5D. One GPU. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; echo "S5G START $(date)"; D="$PY $G/geo_s5g.py"
for t in gemma4_1w q38_1w; do [ -f $ST/${t}_s5seqkd4/g3c_geo_s0_log.json ] || { echo "S5G FAILED: seqkd4 student of S5D missing ($t)"; exit 1; }; done
[ -d $ST/gemma4_1w_s5gad4/smoke/rl_lr2e-05/gen_1 ] || { $D stage=warm tt=gm test=1 && $D stage=rl tt=gm lr=2e-5 test=1; } || { echo "S5G SMOKE FAILED"; exit 1; }
for tt in gm qw; do
  $D stage=warm tt=$tt || { echo "S5G WARM FAILED $tt"; exit 1; }
  for lr in 5e-6 2e-5; do $D stage=rl tt=$tt lr=$lr || { echo "S5G RL FAILED $tt $lr"; exit 1; }; echo "S5G LR DONE $tt $lr $(date)"; done
  $D stage=select tt=$tt || { echo "S5G SELECT FAILED $tt"; exit 1; }
  $D stage=readvr tt=$tt || { echo "S5G VR FAILED $tt"; exit 1; }
  $D stage=read tt=$tt || { echo "S5G READ FAILED $tt"; exit 1; }
  echo "S5G ARM DONE $tt $(date)"; done
$D stage=analyze || { echo "S5G ANALYZE FAILED"; exit 1; }
echo "S5G DONE $(date)"
