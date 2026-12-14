#!/bin/bash
# ST (README "ST lock"): single-teacher students geo / v4 / v32 (seeds 0-2; seed by seed so every arm has seed 0 first) -> reads on gd_nk, gd_nh, gd_ng, gd_nf -> locked analysis. Usage: geo_st.sh <teacher>. Resumable.
set -uo pipefail
T=$1
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts
PY=/data/models/cape_ws/venv/bin/python
O=/data/models/graybox_ws/outputs/geodistill/st
cd /home/arya/new_safety/cape
echo "ST START $T $(date)"
[ -s $O/${T}_geo/g3c_data.json ] && [ -s $O/${T}_v4/g3c_data.json ] && [ -s $O/${T}_v32/g3c_data.json ] || $PY $G/geo_st.py stage=data teacher=$T || { echo "ST DATA FAILED"; exit 1; }
for s in 0 1 2; do
  for a in v4 v32 geo; do
    m=$([ $a = geo ] && echo geo || echo verdict)
    [ -s $O/${T}_$a/lora_g3c_${m}_s$s/adapter_config.json ] || $PY $G/geo_st.py stage=train teacher=$T arm=$a seed=$s || { echo "ST TRAIN FAILED $a $s"; exit 1; }
    echo "ST TRAINED $T $a $s $(date)"
    for sp in gd_nk gd_nh gd_ng gd_nf; do $PY $G/geo_st.py stage=read teacher=$T arm=$a seed=$s split=$sp || { echo "ST READ FAILED $a $s $sp"; exit 1; }; done
    echo "ST READ $T $a $s $(date)"
  done
done
$PY $G/geo_st.py stage=analyze teacher=$T || { echo "ST ANALYZE FAILED"; exit 1; }
echo "ST DONE $T $(date)"
