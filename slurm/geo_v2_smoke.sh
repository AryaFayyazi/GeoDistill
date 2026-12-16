#!/bin/bash
# V2 smoke test (README "V2 smoke test"): seed 0, used data. A subset of slurm/geo_v2.sh; the V2 stage skips what is done here. One GPU:
# three training streams share it (each needs a fraction of the memory), then the reads run one at a time.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G
cd /home/arya/new_safety/cape; echo "V2S START $(date)"
tn() { case $1 in gm) echo gemma4_1w;; qw) echo q38_1w;; esac; }; tg() { [ $1 = g2 ] && echo geo || echo verdict; }
$PY $G/geo_v2.py stage=check || { echo "V2S CHECK FAILED"; exit 1; }
for A in g2 t2; do $PY $G/geo_v2.py stage=train tt=gm arm=$A seed=0 test=1 || { echo "V2S TRAINTEST FAILED $A"; exit 1; }; done
echo "V2S TRAINTEST OK $(date)"
tr1() { [ -d $ST/$(tn $1)_$2/lora_g3c_$(tg $2)_s0 ] || $PY $G/geo_v2.py stage=train tt=$1 arm=$2 seed=0; }
( tr1 gm g2 ) & P1=$!; ( tr1 qw g2 ) & P2=$!; ( tr1 gm t2 && tr1 qw t2 && tr1 gm p2 && tr1 qw p2 ) & P3=$!
BAD=0; for P in $P1 $P2 $P3; do wait $P || BAD=1; done
if [ $BAD = 1 ]; then echo "V2S a parallel training stopped; run what is missing one at a time $(date)"
  for TT in gm qw; do for A in g2 t2 p2; do tr1 $TT $A || { echo "V2S TRAIN FAILED $TT $A"; exit 1; }; done; done; fi
echo "V2S TRAIN DONE $(date)"
rd() { for sp in gd_fd gd_nk gd_nh gd_ng gd_nf; do $PY $G/geo_v2.py stage=read tt=$1 arm=$2 seed=0 split=$sp || { echo "V2S READ FAILED $1 $2 $sp"; exit 1; }; done; echo "V2S ARM DONE $1 $2 $(date)"; }
rd gm g2; rd qw g2; rd gm t2; rd qw t2
$PY $G/geo_v2_smoke.py arms=g2,t2 || { echo "V2S ANALYZE FAILED"; exit 1; }; echo "V2S RESULT g2,t2 $(date)"
rd gm p2; rd qw p2
$PY $G/geo_v2_smoke.py arms=g2,t2,p2 || { echo "V2S ANALYZE FAILED"; exit 1; }; echo "V2S RESULT g2,t2,p2 $(date)"
echo "V2S DONE $(date)"
