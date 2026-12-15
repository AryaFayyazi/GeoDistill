#!/bin/bash
# BX smoke (training pool only; no test data): every BX stage on 4-8 calls, both teachers' text generation timed.
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts
PY=/data/models/cape_ws/venv/bin/python
B=$G/geo_bx.py
cd /home/arya/new_safety/cape
echo "BXS START $(date)"
for TT in gm qw; do t0=$(date +%s); $PY $B stage=tdata tt=$TT limit=8 || { echo "BXS FAILED tdata $TT"; exit 1; }; echo "BXS TDATA $TT seconds $(( $(date +%s) - t0 ))"; done
$PY $B stage=sdata limit=8 || { echo "BXS FAILED sdata"; exit 1; }
$PY $B stage=sft tt=gm seed=0 lr=0.0001 test=1 || { echo "BXS FAILED sft"; exit 1; }
$PY $B stage=dpo tt=gm seed=0 lr=2e-5 test=1 || { echo "BXS FAILED dpo"; exit 1; }
$PY $B stage=rl tt=gm arm=ropd lr=2e-5 seed=0 test=1 || { echo "BXS FAILED ropd"; exit 1; }
$PY $B stage=rl tt=gm arm=gad lr=2e-5 seed=0 test=1 || { echo "BXS FAILED gad"; exit 1; }
$PY $B stage=readvr tt=gm arm=seqkd model=seqkd_lr0.0001_s0_test split=pool_val || { echo "BXS FAILED readvr"; exit 1; }
$PY $B stage=read1 tt=gm arm=seqkd model=seqkd_lr0.0001_s0_test split=pool_val || { echo "BXS FAILED read1"; exit 1; }
echo "BXS DONE $(date)"
