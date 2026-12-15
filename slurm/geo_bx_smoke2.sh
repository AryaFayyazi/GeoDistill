#!/bin/bash
# BX smoke 2 (training pool only; no test data): cleaned teacher text, all four assessments, every stage timed.
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts
PY=/data/models/cape_ws/venv/bin/python
B=$G/geo_bx.py; O=/data/models/graybox_ws/outputs/geodistill
[ -f $G/geo_bx.next.py ] && mv $G/geo_bx.next.py $B
cd /home/arya/new_safety/cape
rm -rf $O/bx_teacher_test_*.json $O/bx_student0_test.json $O/st/gemma4_1w_{gad,ropd}/rl_*_test $O/st/gemma4_1w_{seqkd,soda}/*_test* 
rm -f $O/st/gemma4_1w_seqkd/*_test_pool_val.json
run() { t0=$(date +%s); $PY $B "$@" || { echo "BXS FAILED $*"; exit 1; }; echo "BXS OK $(( $(date +%s) - t0 )) s: $*"; }
echo "BXS START $(date)"
run stage=tdata tt=gm limit=48
run stage=tdata tt=qw limit=48
run stage=sdata limit=48
run stage=sft tt=gm seed=0 lr=0.0001 test=1
run stage=dpo tt=gm seed=0 lr=2e-5 test=1
run stage=rl tt=gm arm=ropd lr=2e-5 seed=0 test=1
run stage=rl tt=gm arm=gad lr=2e-5 seed=0 test=1
run stage=readvr tt=gm arm=seqkd model=seqkd_lr0.0001_s0_test split=pool_val
run stage=read1 tt=gm arm=seqkd model=seqkd_lr0.0001_s0_test split=pool_val
echo "BXS DONE $(date)"
