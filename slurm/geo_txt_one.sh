#!/bin/bash
# geo_txt_seeds.sh for ONE open teacher (same steps, same order): seeds 1 and 2 of its text baseline. One GPU. Resumable.
# TT=gm|qw ARM=seqkd4|soda4|gad4 (the winner on development, seed 0)
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/graybox/scripts
case ${TT:-} in gm) t=gemma4_1w;; qw) t=q38_1w;; *) echo "TXT FAILED: unknown teacher '${TT:-}'"; exit 1;; esac
case ${ARM:-} in seqkd4|soda4|gad4) ;; *) echo "TXT FAILED: unknown arm '${ARM:-}'"; exit 1;; esac
[ -f $ST/${t}_s5$ARM/select.json ] || [ $ARM = seqkd4 ] || { echo "TXT FAILED: no seed-0 selection for $TT $ARM"; exit 1; }
cd /home/arya/new_safety/cape; T="$PY $G/geo_txt_seeds.py"; echo "TXT START $TT=$ARM $(date)"
[ -n "${DRY:-}" ] && { echo "TXT DRY OK"; exit 0; }
for s in 1 2; do
  $T seed=$s stage=sft tt=$TT || { echo "TXT SFT FAILED $TT $s"; exit 1; }
  case $ARM in soda4) $T seed=$s stage=dpo tt=$TT;; gad4) $T seed=$s stage=gad tt=$TT;; *) true;; esac || { echo "TXT TRAIN FAILED $TT $ARM $s"; exit 1; }
  $T seed=$s stage=readvr tt=$TT arm=$ARM || { echo "TXT VR FAILED $TT $ARM $s"; exit 1; }
  $T seed=$s stage=read tt=$TT arm=$ARM || { echo "TXT READ FAILED $TT $ARM $s"; exit 1; }
  echo "TXT ARM DONE $TT $ARM $s $(date)"; done
echo "TXT DONE $(date)"
