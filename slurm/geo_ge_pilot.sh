#!/bin/bash
# GE dev pilot: n=500, geo + verdict, seeds 0-2, 4 epochs; frozen reads on spent splits gd_nf, gd_ng, gd_nh; analysis. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src
PY=/data/models/cape_ws/venv/bin/python
O=/data/models/graybox_ws/outputs/geodistill/ge_n500
cd /home/arya/new_safety/cape
echo "GE START $(date)"
for S in 0 1 2; do for A in verdict geo; do
  [ -d $O/lora_g3c_${A}_s$S ] || $PY $G/geo_ge.py stage=train n=500 arm=$A seed=$S epochs=4 || { echo "GE TRAIN FAILED $A $S"; exit 1; }
done; done
for SP in gd_nh gd_ng gd_nf; do for M in verdict_s0 geo_s0 verdict_s1 geo_s1 verdict_s2 geo_s2; do
  $PY $G/geo_ge.py stage=read n=500 model=$M split=$SP || { echo "GE READ FAILED $M $SP"; exit 1; }; done; done
$PY $G/diag_ge.py 500 || { echo "GE ANALYZE FAILED"; exit 1; }
echo "GE DONE $(date)"
