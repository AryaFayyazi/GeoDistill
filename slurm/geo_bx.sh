#!/bin/bash
# BX (README "BX lock"): GeoOPD vs black-box distillation baselines (SeqKD, SODA, GAD, ROPD) on the fresh families gd_fd.
# Resumable: finished files and adapters are skipped.
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts
PY=/data/models/cape_ws/venv/bin/python
B=$G/geo_bx.py
O=/data/models/graybox_ws/outputs/geodistill
ST=$O/st
cd /home/arya/new_safety/cape
echo "BX START $(date)"
[ -s /home/arya/new_safety/cape/outputs/capebench/gd_fd/scenarios.jsonl ] || { echo "BX FAILED: gd_fd missing (CK)"; exit 1; }
T_() { case $1 in gm) echo gemma4_1w;; qw) echo q38_1w;; esac; }
# 1. teacher text (4 assessments + rubric per pool call) and the untrained student's own assessments
for TT in gm qw; do $PY $B stage=tdata tt=$TT || { echo "BX FAILED tdata $TT"; exit 1; }; echo "BX TDATA DONE $TT $(date)"; done
$PY $B stage=sdata || { echo "BX FAILED sdata"; exit 1; }
$PY $B stage=costs || { echo "BX FAILED costs"; exit 1; }
# 2. per arm: lr grid on seed 0 -> pool-val vr read -> select -> seeds 1, 2 (arms in order: each needs the seqkd choice)
grid() { case $1 in seqkd) echo "5e-05 0.0001 0.0002";; *) echo "5e-06 2e-05";; esac; }
train() {  # tt arm lr seed
  case $2 in seqkd) $PY $B stage=sft tt=$1 seed=$4 lr=$3;; soda) $PY $B stage=dpo tt=$1 seed=$4 lr=$3;; *) $PY $B stage=rl tt=$1 arm=$2 lr=$3 seed=$4;; esac; }
for A in seqkd soda gad ropd; do
  for TT in gm qw; do T=$(T_ $TT)
    for LR in $(grid $A); do M=$($PY $B stage=name tt=$TT arm=$A lr=$LR seed=0 | tail -1)
      [ -d $ST/${T}_$A/lora_g3c_$M ] || train $TT $A $LR 0 || { echo "BX FAILED train $TT $A $LR 0"; exit 1; }
      $PY $B stage=readvr tt=$TT arm=$A model=$M split=pool_val || { echo "BX FAILED gridread $TT $A $LR"; exit 1; }
      echo "BX GRID DONE $TT $A $LR $(date)"; done; done
  $PY $B stage=select || { echo "BX FAILED select $A"; exit 1; }
  for TT in gm qw; do T=$(T_ $TT)
    for s in 1 2; do M=$($PY $B stage=name tt=$TT arm=$A seed=$s | tail -1)
      [ -d $ST/${T}_$A/lora_g3c_$M ] || train $TT $A "$($PY -c "import json;print(json.load(open('/home/arya/geodistill/results/geo_bx_select.json'))['$TT']['$A']['chosen'])")" $s || { echo "BX FAILED train $TT $A $s"; exit 1; }
      echo "BX TRAIN DONE $TT $A $s $(date)"; done; done
done
# 3. dev reads (4 old ST splits; one-word and vr) -> read-out choice, before any gd_fd read of a new arm
for TT in gm qw; do for A in seqkd soda gad ropd; do for s in 0 1 2; do M=$($PY $B stage=name tt=$TT arm=$A seed=$s | tail -1)
  for sp in gd_nf gd_ng gd_nh gd_nk; do
    $PY $B stage=read1 tt=$TT arm=$A model=$M split=$sp || { echo "BX FAILED devread1 $TT $A $s $sp"; exit 1; }
    $PY $B stage=readvr tt=$TT arm=$A model=$M split=$sp || { echo "BX FAILED devreadvr $TT $A $s $sp"; exit 1; }
  done; done; echo "BX DEVREAD DONE $TT $A $(date)"; done; done
$PY $B stage=dev || { echo "BX FAILED dev"; exit 1; }
# 4. test reads on gd_fd (geo / v32 / own come from the CK job; read here only if missing)
[ -f $ST/ck_own/g3c_read_base_gd_fd.json ] || $PY $G/geo_ck.py stage=readown which=own || { echo "BX FAILED own"; exit 1; }
for TT in gm qw; do for A in geo v32; do for s in 0 1 2; do
  $PY $G/geo_ck.py stage=read tt=$TT arm=$A seed=$s split=gd_fd || { echo "BX FAILED read $TT $A $s"; exit 1; }; done; done; done
for TT in gm qw; do for A in seqkd soda gad ropd; do for s in 0 1 2; do M=$($PY $B stage=name tt=$TT arm=$A seed=$s | tail -1)
  $PY $B stage=read1 tt=$TT arm=$A model=$M split=gd_fd || { echo "BX FAILED read1 $TT $A $s"; exit 1; }
  $PY $B stage=readvr tt=$TT arm=$A model=$M split=gd_fd || { echo "BX FAILED readvr $TT $A $s"; exit 1; }
done; echo "BX READ DONE $TT $A $(date)"; done; done
# 5. analysis
$PY $B stage=analyze > /home/arya/geodistill/results/geo_bx.log 2>&1 || { echo "BX FAILED analyze"; exit 1; }
grep "BX PRIMARY" /home/arya/geodistill/results/geo_bx.log
echo "BX DONE $(date)"
