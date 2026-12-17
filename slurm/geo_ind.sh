#!/bin/bash
# IND (README "IND"): CK arms with independent teacher answers, seed 0. Used data. One GPU. Resumable: finished parts are skipped.
set -uo pipefail
G=/home/arya/geodistill/scripts; O=/data/models/graybox_ws/outputs/geodistill; ST=$O/st; PY=/data/models/cape_ws/venv/bin/python
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G
cd /home/arya/new_safety/cape; echo "IND START $(date)"
for T in gemma4_1w q38_1w; do $PY $G/geo_ind.py stage=ckread teacher=$T || { echo "IND CKREAD FAILED $T"; exit 1; }; done
[ -f $ST/q38_1w_tsi/g3c_data.json ] || $PY $G/geo_ind.py stage=data || { echo "IND DATA FAILED"; exit 1; }; echo "IND DATA DONE $(date)"
tn() { case $1 in gm) echo gemma4_1w;; qw) echo q38_1w;; esac; }; tg() { [ $1 = geoi ] && echo geo || echo verdict; }
tr1() { [ -d $ST/$(tn $1)_$2/lora_g3c_$(tg $2)_s0 ] || { $PY $G/geo_ind.py stage=train tt=$1 arm=$2 seed=0 && echo "IND TRAINED $1 $2 $(date)"; }; }
( tr1 gm geoi ) & P1=$!; ( tr1 qw geoi ) & P2=$!; ( tr1 gm v32i && tr1 qw v32i && tr1 gm cki && tr1 qw cki && tr1 gm tsi && tr1 qw tsi ) & P3=$!
BAD=0; for P in $P1 $P2 $P3; do wait $P || BAD=1; done
[ $BAD = 1 ] && for TT in gm qw; do for A in geoi v32i cki tsi; do tr1 $TT $A || { echo "IND TRAIN FAILED $TT $A"; exit 1; }; done; done
echo "IND TRAIN DONE $(date)"
for TT in gm qw; do for A in geoi v32i cki tsi; do for sp in gd_fd gd_nk gd_nh gd_ng gd_nf; do $PY $G/geo_ind.py stage=read tt=$TT arm=$A seed=0 split=$sp || { echo "IND READ FAILED $TT $A $sp"; exit 1; }; done; done; done
$PY $G/geo_ind.py stage=analyze seeds=0 || { echo "IND ANALYZE FAILED"; exit 1; }
echo "IND DONE $(date)"
