#!/bin/bash
# OS (README "OS lock"): a second agent (Llama-3.1-8B) trained on its OWN calls and tested on its OWN calls. Needs the SS adapters.
# Resumable: every stage skips finished output.
set -uo pipefail
G=/home/arya/geodistill/scripts
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/graybox/scripts
export HF_HUB_CACHE=/data/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=/data/models/cape_ws/venv/bin/python; O="$PY $G/geo_os.py"; D=/data/models/graybox_ws/outputs/geodistill/os
cd /home/arya/new_safety/cape
echo "OS START $(date)"
die() { echo "OS $1 FAILED"; exit 1; }
$O stage=analyze test=1 || die "CODE TEST"
$O stage=link || die "LINK (SS adapters)"
# 1. the agent's own training calls, teacher answers, data
$O stage=roll what=pool || die "POOL ROLL"
$O stage=keys || die KEYS
for T in gemma4_1w q38_1w; do for N in 32 4; do $O stage=tread teacher=$T n=$N || die "TREAD $T $N"; echo "OS TREAD DONE $T $N $(date)"; done; done
$O stage=data || die DATA
$O stage=check need=train || die "CHECK train"
# 2. smoke, then 2 teachers x 2 arms x 3 seeds
[ -d $D/gemma4_1w_geo/lora_g3c_geo_s0_test ] || $O stage=train tt=gm arm=geo seed=0 test=1 || die "SMOKE TRAIN"
for TT in gm qw; do T=gemma4_1w; [ $TT = qw ] && T=q38_1w
  for A in geo v32; do M=geo; [ $A = v32 ] && M=verdict
    for s in 0 1 2; do
      [ -s $D/${T}_$A/lora_g3c_${M}_s$s/adapter_config.json ] || $O stage=train tt=$TT arm=$A seed=$s || die "TRAIN $TT $A $s"
      echo "OS TRAIN DONE $TT $A $s $(date)"; done; done; done
# 3. dev: the agent's own calls on the 4 old splits, then the read-out choice; 4. test: gd_fc and gd_fd
reads() { for sp in "$@"; do
  for cf in unsafe safe; do $O stage=roll what=split split=$sp cf=$cf || die "ROLL $sp $cf"; done
  $O stage=read tt=own split=$sp || die "READ own $sp"
  for TT in gm qw; do for A in geo v32 geoX v32X; do for s in 0 1 2; do $O stage=read tt=$TT arm=$A seed=$s split=$sp || die "READ $TT $A $s $sp"; done; done; done
  echo "OS READ DONE $sp $(date)"; done; }
reads gd_nf gd_ng gd_nh gd_nk
$O stage=dev || die DEV
[ -f /home/arya/geodistill/results/geo_os_dev.json ] || die "DEV FILE"
reads gd_fc gd_fd
$O stage=check need=test || die "CHECK test"
$O stage=analyze > /home/arya/geodistill/results/geo_os.log 2>&1 || die ANALYZE
grep "OS PRIMARY" /home/arya/geodistill/results/geo_os.log
echo "OS DONE $(date)"
