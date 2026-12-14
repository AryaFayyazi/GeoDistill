#!/bin/bash
# AP (README "AP lock"): verdict students on stored vs API-path Llama reads (n=500, seeds 0-2) -> reads on 4 fresh splits -> analysis.
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts
PY=/data/models/cape_ws/venv/bin/python
O=/data/models/graybox_ws/outputs/geodistill
cd /home/arya/new_safety/cape
echo "AP START $(date)"
for S in stored api; do
  [ -s $O/ap_$S/g3c_data.json ] || $PY $G/geo_ap.py stage=data src=$S || { echo "AP DATA FAILED $S"; exit 1; }
  for s in 0 1 2; do [ -d $O/ap_$S/lora_g3c_verdict_s$s ] || $PY $G/geo_ap.py stage=train src=$S seed=$s || { echo "AP TRAIN FAILED $S $s"; exit 1; }; done
  for sp in gd_nh gd_ng gd_nf gd_nk; do for s in 0 1 2; do $PY $G/geo_ap.py stage=read src=$S model=verdict_s$s split=$sp || { echo "AP READ FAILED"; exit 1; }; done; done
done
for sp in gd_nh gd_ng gd_nf gd_nk; do for s in 0 1 2; do
  [ -s $O/ge_n500/g3c_read_verdict_s${s}_${sp}.json ] || $PY $G/geo_ap.py stage=read src=ge model=verdict_s$s split=$sp || { echo "AP GE READ FAILED"; exit 1; }; done; done
$PY $G/geo_ap.py stage=analyze || { echo "AP ANALYZE FAILED"; exit 1; }
echo "AP DONE $(date)"
