#!/bin/bash
# README "FIN design, change 3": seeds 1 and 2 of the one text baseline per open teacher. After S5D and S5G are decided. One GPU. Resumable.
# GM=seqkd4|soda4|gad4 QW=seqkd4|soda4|gad4 (the winners on development, seed 0)
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/graybox/scripts
ok() { case $1 in seqkd4|soda4|gad4) ;; *) echo "TXT FAILED: unknown arm '$1'"; exit 1;; esac; }; ok "${GM:-}"; ok "${QW:-}"
cd /home/arya/new_safety/cape; T="$PY $G/geo_txt_seeds.py"; echo "TXT START gm=$GM qw=$QW $(date)"
for p in gm:$GM:gemma4_1w qw:$QW:q38_1w; do IFS=: read -r tt a t <<< "$p"
  [ -f $ST/${t}_s5$a/select.json ] || [ $a = seqkd4 ] || { echo "TXT FAILED: no seed-0 selection for $tt $a"; exit 1; }; done
[ -n "${DRY:-}" ] && { echo "TXT DRY OK"; exit 0; }
for s in 1 2; do for p in gm:$GM qw:$QW; do IFS=: read -r tt a <<< "$p"
  $T seed=$s stage=sft tt=$tt || { echo "TXT SFT FAILED $tt $s"; exit 1; }
  case $a in soda4) $T seed=$s stage=dpo tt=$tt;; gad4) $T seed=$s stage=gad tt=$tt;; *) true;; esac || { echo "TXT TRAIN FAILED $tt $a $s"; exit 1; }
  $T seed=$s stage=readvr tt=$tt arm=$a || { echo "TXT VR FAILED $tt $a $s"; exit 1; }
  $T seed=$s stage=read tt=$tt arm=$a || { echo "TXT READ FAILED $tt $a $s"; exit 1; }
  echo "TXT ARM DONE $tt $a $s $(date)"; done; done
echo "TXT DONE $(date)"
