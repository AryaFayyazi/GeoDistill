#!/bin/bash
# S5D (README "S5D plan"): text distillation on GeoOPD's own four questions (SeqKD4, SODA4), seed 0, both teachers. One GPU. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; echo "S5D START $(date)"; tn() { case $1 in gm) echo gemma4_1w;; qw) echo q38_1w;; esac; }; D="$PY $G/geo_s5d.py"
for tt in gm qw; do $D stage=tdata tt=$tt || { echo "S5D TDATA FAILED $tt"; exit 1; }; done
$D stage=sdata || { echo "S5D SDATA FAILED"; exit 1; }
[ -d $ST/gemma4_1w_s5seqkd4/lora_g3c_seqkd4_s0_test ] || $D stage=sft tt=gm test=1 || { echo "S5D SMOKE FAILED"; exit 1; }
for tt in gm qw; do F=$ST/$(tn $tt)_s5
  [ -f ${F}seqkd4/g3c_geo_s0_log.json ] || $D stage=sft tt=$tt || { echo "S5D SFT FAILED $tt"; exit 1; }
  for lr in 5e-06 2e-05; do for n in 100 400; do [ -f ${F}soda4/g3c_soda4_lr${lr}_n${n}_s0_log.json ] || $D stage=dpo tt=$tt lr=$lr n=$n || { echo "S5D DPO FAILED $tt $lr $n"; exit 1; }; done; done
  $D stage=select tt=$tt || { echo "S5D SELECT FAILED $tt"; exit 1; }
  for a in seqkd4 soda4; do
    $D stage=readvr tt=$tt arm=$a || { echo "S5D VR FAILED $tt $a"; exit 1; }
    $D stage=read tt=$tt arm=$a || { echo "S5D READ FAILED $tt $a"; exit 1; }
    echo "S5D ARM DONE $tt $a $(date)"; done; done
$D stage=analyze || { echo "S5D ANALYZE FAILED"; exit 1; }
echo "S5D DONE $(date)"
