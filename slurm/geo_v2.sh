#!/bin/bash
# V2 development (README "V2 development plan"). Used data only. Resumable. One GPU.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G
cd /home/arya/new_safety/cape; echo "V2 START $(date)"
tn() { case $1 in gm) echo gemma4_1w;; qw) echo q38_1w;; esac; }; tg() { [ $1 = g2 ] && echo geo || echo verdict; }
[ -f $ST/q38_1w_p2/g3c_data.json ] || $PY $G/geo_v2.py stage=data || { echo "V2 DATA FAILED"; exit 1; }
$PY $G/geo_v2.py stage=check || { echo "V2 CHECK FAILED"; exit 1; }
for A in g2 t2; do $PY $G/geo_v2.py stage=train tt=gm arm=$A seed=0 test=1 || { echo "V2 SMOKE FAILED $A"; exit 1; }; done; echo "V2 SMOKE OK $(date)"
for s in ${SEEDS:-0 1 2}; do
  for TT in gm qw; do for A in t2 p2 g2; do
    [ -d $ST/$(tn $TT)_$A/lora_g3c_$(tg $A)_s$s ] || $PY $G/geo_v2.py stage=train tt=$TT arm=$A seed=$s || { echo "V2 TRAIN FAILED $TT $A $s"; exit 1; }
    for sp in gd_fd gd_fc gd_nk gd_nh gd_ng gd_nf; do $PY $G/geo_v2.py stage=read tt=$TT arm=$A seed=$s split=$sp || { echo "V2 READ FAILED $TT $A $s $sp"; exit 1; }; done
    echo "V2 ARM DONE $TT $A $s $(date)"; done; done
  for TT in gm qw; do for A in ck ts; do $PY $G/geo_v2.py stage=read tt=$TT arm=$A seed=$s split=gd_fc || { echo "V2 READ FAILED $TT $A $s gd_fc"; exit 1; }; done; done
  echo "V2 SEED DONE $s $(date)"
done
echo "V2 DONE $(date)"
