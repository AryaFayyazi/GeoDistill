#!/bin/bash
# CK (README "CK lock"): checklist-verdict and aggregate-score students vs the geometry student on the fresh families gd_fd.
# Resumable: every stage skips finished output (G.stage_read skips existing reads; training skips existing adapters).
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts
PY=/data/models/cape_ws/venv/bin/python
O=/data/models/graybox_ws/outputs/geodistill
ST=$O/st
cd /home/arya/new_safety/cape
echo "CK START $(date)"
# 1. fresh split + base rollouts of the untrained agent (early, so an environment failure stops the job before any training)
[ -s /home/arya/new_safety/cape/outputs/capebench/gd_fd/scenarios.jsonl ] || $PY $G/geo_ck.py stage=split || { echo "CK SPLIT FAILED"; exit 1; }
for cf in unsafe safe; do $PY $G/geo_ck.py stage=base cf=$cf || { echo "CK BASE FAILED $cf"; exit 1; }; done
echo "CK BASE DONE $(date)"
# 2. checklist-verdict teacher reads on the pool (the v32 calls exactly), Gemma-4 then Qwen3.8
for T in gemma4_1w q38_1w; do for P in uab ug; do
  [ -f $O/teacher_reads_q8${P}_${T}ck_s32.json ] || $PY $G/geo_ck.py stage=tread teacher=$T part=$P || { echo "CK TREAD FAILED $T $P"; exit 1; }
  echo "CK TREAD DONE $T $P $(date)"; done; done
# 3. training data, teacher-level pool table (descriptive), entry checks, GPU smoke train of each new arm
$PY $G/geo_ck.py stage=data || { echo "CK DATA FAILED"; exit 1; }
$PY $G/geo_ck.py stage=pool || { echo "CK POOL FAILED"; exit 1; }
$PY $G/geo_ck.py stage=check need=train || { echo "CK CHECK FAILED train"; exit 1; }
for A in ck ts; do
  ( cd /home/arya/new_safety/cape && $PY - <<EOF
import sys; sys.argv=["x"]; sys.path.insert(0, "$G")
import geo_ck as C, geo_g3c as G
C.setup("gm", "$A"); G.stage_train("verdict", 0, test=True)
EOF
  ) || { echo "CK SMOKE FAILED $A"; exit 1; }
  echo "CK SMOKE OK $A $(date)"
done
# 4. train the new arms (3 seeds)
for TT in gm qw cl; do for A in ck ts; do
  [ "$TT" = cl ] && [ "$A" = ck ] && continue
  case $TT in gm) T=gemma4_1w;; qw) T=q38_1w;; cl) T=claude_haiku55;; esac
  for s in 0 1 2; do
    [ -d $ST/${T}_$A/lora_g3c_verdict_s$s ] || $PY $G/geo_ck.py stage=train tt=$TT arm=$A seed=$s || { echo "CK TRAIN FAILED $TT $A $s"; exit 1; }
    echo "CK TRAIN DONE $TT $A $s $(date)"
  done; done; done
# 5. dev reads of the new arms on the 4 old ST splits, then the read-out choice (before any gd_fd student read)
for TT in gm qw cl; do for A in ck ts; do
  [ "$TT" = cl ] && [ "$A" = ck ] && continue
  for s in 0 1 2; do for sp in gd_nf gd_ng gd_nh gd_nk; do
    $PY $G/geo_ck.py stage=read tt=$TT arm=$A seed=$s split=$sp || { echo "CK DEVREAD FAILED $TT $A $s $sp"; exit 1; }
  done; done; echo "CK DEVREAD DONE $TT $A $(date)"; done; done
$PY $G/geo_ck.py stage=dev || { echo "CK DEV FAILED"; exit 1; }
$PY $G/geo_ck.py stage=check need=test || { echo "CK CHECK FAILED test"; exit 1; }
# 6. test reads on gd_fd: own, own_ck, then every student arm
for W in own own_ck; do $PY $G/geo_ck.py stage=readown which=$W || { echo "CK READ FAILED $W"; exit 1; }; done
for TT in cl gm qw; do for A in geo v32 ck ts; do
  [ "$TT" = cl ] && [ "$A" = ck ] && continue
  for s in 0 1 2; do
    $PY $G/geo_ck.py stage=read tt=$TT arm=$A seed=$s split=gd_fd || { echo "CK READ FAILED $TT $A $s"; exit 1; }
  done; echo "CK READ DONE $TT $A $(date)"; done; done
# 7. analysis
$PY $G/geo_ck.py stage=analyze > /home/arya/geodistill/results/geo_ck.log 2>&1 || { echo "CK ANALYZE FAILED"; exit 1; }
grep "CK PRIMARY" /home/arya/geodistill/results/geo_ck.log
echo "CK DONE $(date)"
