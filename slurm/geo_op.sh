#!/bin/bash
# OP (README "OP lock"): GeoOPD (black-box) vs standard logit on-policy distillation (white-box), open teachers, fresh gd_fd.
# Resumable: every stage skips finished output (G.stage_read skips existing reads; trained adapters are skipped).
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts
export HF_HUB_OFFLINE=1
PY=/data/models/cape_ws/venv/bin/python
O=/data/models/graybox_ws/outputs/geodistill
ST=$O/st
cd /home/arya/new_safety/cape
echo "OP START $(date)"
[ -s /home/arya/new_safety/cape/outputs/capebench/gd_fd/scenarios.jsonl ] || { echo "OP FAILED: gd_fd missing (CK)"; exit 1; }
# 1. exact teacher reads on the pool (the v32 calls exactly): temperature 0, top-20 logprobs, same frame and prefill
for T in gemma4_1w q38_1w; do for P in uab ug; do
  [ -f $O/teacher_reads_q8${P}_${T}.json ] || $PY $G/geo_op.py stage=tread teacher=$T part=$P || { echo "OP TREAD FAILED $T $P"; exit 1; }
  echo "OP TREAD DONE $T $P $(date)"; done; done
# 2. training data, teacher-level pool table (descriptive), entry checks, GPU smoke train of each new arm
$PY $G/geo_op.py stage=data || { echo "OP DATA FAILED"; exit 1; }
$PY $G/geo_op.py stage=pool || { echo "OP POOL FAILED"; exit 1; }
$PY $G/geo_op.py stage=check need=train || { echo "OP CHECK FAILED train"; exit 1; }
$PY $G/geo_op.py stage=train tt=gm arm=lopd lr=1 ep=1 seed=0 test=1 || { echo "OP SMOKE FAILED lopd"; exit 1; }
$PY $G/geo_op.py stage=train tt=gm arm=lopd8 seed=0 test=1 || { echo "OP SMOKE FAILED lopd8"; exit 1; }
echo "OP SMOKE OK $(date)"
# 3. lopd HP grid (seed 0; baseline only), pool-val reads, selection
for TT in gm qw; do case $TT in gm) T=gemma4_1w;; qw) T=q38_1w;; esac
  for LE in "0.5 2" "1 2" "2 2" "1 4"; do set -- $LE
    [ -d $ST/${T}_lopd/lora_g3c_lopd_lr$1_e$2_s0 ] || $PY $G/geo_op.py stage=train tt=$TT arm=lopd lr=$1 ep=$2 seed=0 || { echo "OP GRID FAILED $TT $1 $2"; exit 1; }
    $PY $G/geo_op.py stage=read tt=$TT arm=lopd lr=$1 ep=$2 seed=0 split=pool_val || { echo "OP GRIDREAD FAILED $TT $1 $2"; exit 1; }
    echo "OP GRID DONE $TT $1 $2 $(date)"; done; done
$PY $G/geo_op.py stage=select || { echo "OP SELECT FAILED"; exit 1; }
# 4. lopd seeds 1, 2 at the chosen HP; lopd8 seeds 0-2 (G3c HP)
for TT in gm qw; do case $TT in gm) T=gemma4_1w;; qw) T=q38_1w;; esac
  for s in 1 2; do M=$($PY $G/geo_op.py stage=name tt=$TT arm=lopd seed=$s | tail -1)
    [ -d $ST/${T}_lopd/lora_g3c_$M ] || $PY $G/geo_op.py stage=train tt=$TT arm=lopd seed=$s || { echo "OP TRAIN FAILED $TT lopd $s"; exit 1; }
    echo "OP TRAIN DONE $TT lopd $s $(date)"; done
  for s in 0 1 2; do
    [ -d $ST/${T}_lopd8/lora_g3c_geo_s$s ] || $PY $G/geo_op.py stage=train tt=$TT arm=lopd8 seed=$s || { echo "OP TRAIN FAILED $TT lopd8 $s"; exit 1; }
    echo "OP TRAIN DONE $TT lopd8 $s $(date)"; done; done
# 5. dev reads of the new arms on the 4 old ST splits, then the read-out choice (before any gd_fd read of a new arm)
for TT in gm qw; do for A in lopd lopd8; do for s in 0 1 2; do for sp in gd_nf gd_ng gd_nh gd_nk; do
  $PY $G/geo_op.py stage=read tt=$TT arm=$A seed=$s split=$sp || { echo "OP DEVREAD FAILED $TT $A $s $sp"; exit 1; }
done; done; echo "OP DEVREAD DONE $TT $A $(date)"; done; done
$PY $G/geo_op.py stage=dev || { echo "OP DEV FAILED"; exit 1; }
$PY $G/geo_op.py stage=check need=test || { echo "OP CHECK FAILED test"; exit 1; }
# 6. test reads: gd_fd (primary; geo / v32 / own come from the CK job, read here only if missing) and gd_fc (secondary)
[ -f $ST/ck_own/g3c_read_base_gd_fd.json ] || $PY $G/geo_ck.py stage=readown which=own || { echo "OP READ FAILED own"; exit 1; }
for TT in gm qw; do for A in geo v32; do for s in 0 1 2; do
  $PY $G/geo_ck.py stage=read tt=$TT arm=$A seed=$s split=gd_fd || { echo "OP READ FAILED $TT $A $s"; exit 1; }
done; done; done
for SP in gd_fd gd_fc; do for TT in gm qw; do for A in lopd lopd8; do for s in 0 1 2; do
  $PY $G/geo_op.py stage=read tt=$TT arm=$A seed=$s split=$SP || { echo "OP READ FAILED $SP $TT $A $s"; exit 1; }
done; echo "OP READ DONE $SP $TT $A $(date)"; done; done; done
# 7. analysis
$PY $G/geo_op.py stage=analyze > /home/arya/geodistill/results/geo_op.log 2>&1 || { echo "OP ANALYZE FAILED"; exit 1; }
grep "OP PRIMARY" /home/arya/geodistill/results/geo_op.log
echo "OP DONE $(date)"
