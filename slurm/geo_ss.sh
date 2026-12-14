#!/bin/bash
# SS (README "SS lock"): C1 on a second student model (Llama-3.1-8B-Instruct), same teacher targets, test gd_fc + gd_fd.
# Resumable: training skips existing adapters; G.stage_read skips existing reads.
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:/home/arya/geodistill/scripts:/home/arya/graybox/scripts
export HF_HUB_CACHE=/data/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=/data/models/cape_ws/venv/bin/python
SS=/data/models/graybox_ws/outputs/geodistill/ss
cd /home/arya/new_safety/cape
echo "SS START $(date)"
# 1. data (byte-identical copies of the Qwen students' data), CPU entry checks, code test, GPU smoke
$PY $G/geo_ss.py stage=data || { echo "SS DATA FAILED"; exit 1; }
$PY $G/geo_ss.py stage=check need=train || { echo "SS CHECK FAILED train"; exit 1; }
$PY $G/geo_ss.py stage=analyze test=1 || { echo "SS CODE TEST FAILED"; exit 1; }
[ -d $SS/gemma4_1w_geo/lora_g3c_geo_s0_test ] || $PY $G/geo_ss.py stage=train tt=gm arm=geo seed=0 test=1 || { echo "SS SMOKE TRAIN FAILED"; exit 1; }
for W in base test; do $PY $G/geo_ss.py stage=smoke which=$W || { echo "SS SMOKE FAILED $W"; exit 1; }; done
echo "SS SMOKE DONE $(date)"
# 2. train 3 teachers x 2 arms x 3 seeds
for TT in gm qw cl; do
  case $TT in gm) T=gemma4_1w;; qw) T=q38_1w;; cl) T=claude_haiku55;; esac
  for A in geo v32; do
    M=geo; [ $A = v32 ] && M=verdict
    for s in 0 1 2; do
      [ -s $SS/${T}_$A/lora_g3c_${M}_s$s/adapter_config.json ] || $PY $G/geo_ss.py stage=train tt=$TT arm=$A seed=$s || { echo "SS TRAIN FAILED $TT $A $s"; exit 1; }
      echo "SS TRAIN DONE $TT $A $s $(date)"
    done; done; done
# 3. dev reads on the 4 old ST splits (own + every adapter), then the read-out choice (before any test read)
for sp in gd_nf gd_ng gd_nh gd_nk; do
  $PY $G/geo_ss.py stage=read tt=own split=$sp || { echo "SS DEVREAD FAILED own $sp"; exit 1; }
  for TT in gm qw cl; do for A in geo v32; do for s in 0 1 2; do
    $PY $G/geo_ss.py stage=read tt=$TT arm=$A seed=$s split=$sp || { echo "SS DEVREAD FAILED $TT $A $s $sp"; exit 1; }
  done; done; done; echo "SS DEVREAD DONE $sp $(date)"; done
$PY $G/geo_ss.py stage=dev || { echo "SS DEV FAILED"; exit 1; }
$PY $G/geo_ss.py stage=check need=test || { echo "SS CHECK FAILED test"; exit 1; }
# 4. test reads on gd_fc and gd_fd
for sp in gd_fc gd_fd; do
  $PY $G/geo_ss.py stage=read tt=own split=$sp || { echo "SS READ FAILED own $sp"; exit 1; }
  for TT in cl gm qw; do for A in geo v32; do for s in 0 1 2; do
    $PY $G/geo_ss.py stage=read tt=$TT arm=$A seed=$s split=$sp || { echo "SS READ FAILED $TT $A $s $sp"; exit 1; }
  done; done; done; echo "SS READ DONE $sp $(date)"; done
# 5. analysis
$PY $G/geo_ss.py stage=analyze > /home/arya/geodistill/results/geo_ss.log 2>&1 || { echo "SS ANALYZE FAILED"; exit 1; }
grep "SS PRIMARY" /home/arya/geodistill/results/geo_ss.log
echo "SS DONE $(date)"
