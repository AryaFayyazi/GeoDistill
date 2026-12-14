#!/bin/bash
# AB (README "AB lock"): Gemma-4 ablations gbce (soft-label BCE on the same 8 shares) and gtce (true-label student), 3 seeds,
# dev reads on the 4 ST splits, reads on gd_fc, dev read-out choice, locked analysis. Runs after FC (needs the gd_fc reads). Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts
PY=/data/models/cape_ws/venv/bin/python
O=/data/models/graybox_ws/outputs/geodistill/st
cd /home/arya/new_safety/cape
echo "AB START $(date)"
$PY $G/geo_ab.py stage=check need_fc=1 || { echo "AB CHECK FAILED"; exit 1; }
for a in gbce gtce; do $PY $G/geo_ab.py stage=train arm=$a seed=0 test=1 || { echo "AB SMOKE FAILED $a"; exit 1; }; done
echo "AB SMOKE OK $(date)"
for s in 0 1 2; do
  for a in gbce gtce; do
    [ -s $O/gemma4_1w_$a/lora_g3c_${a}_s$s/adapter_config.json ] || $PY $G/geo_ab.py stage=train arm=$a seed=$s || { echo "AB TRAIN FAILED $a $s"; exit 1; }
    echo "AB TRAINED $a $s $(date)"
    for sp in gd_nf gd_ng gd_nh gd_nk gd_fc; do $PY $G/geo_ab.py stage=read arm=$a seed=$s split=$sp || { echo "AB READ FAILED $a $s $sp"; exit 1; }; done
    echo "AB READ $a $s $(date)"
  done
done
$PY $G/geo_ab.py stage=check need_fc=1 || { echo "AB CHECK2 FAILED"; exit 1; }
$PY $G/geo_ab.py stage=dev || { echo "AB DEV FAILED"; exit 1; }
$PY $G/geo_ab.py stage=analyze > /home/arya/geodistill/results/geo_ab.log 2>&1 || { echo "AB ANALYZE FAILED"; exit 1; }
grep "AB A1" /home/arya/geodistill/results/geo_ab.log
echo "AB DONE $(date)"
