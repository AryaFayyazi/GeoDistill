#!/bin/bash
# G2k teacher reads (README "G2k lock"): closed-model mode n 4 (<t>_s4), BUDGET f 0.2 of the scenarios (budget_keys, rng
# 7300), same calls for every teacher, on q8uab and q8ug. Args: teacher names (without _s4). Resumable (partial files).
set -uo pipefail
G=/home/arya/geodistill/scripts
O=/data/models/graybox_ws/outputs/geodistill
cd /home/arya/new_safety/cape
for T in "$@"; do
  PY=python; [ "$T" = muse_1w ] && PY=/data/models/cape_ws/envs/v030/bin/python
  [ -f $O/teacher_reads_q8uab_${T}_s4.json ] || $PY $G/geo_g2k.py stage=reads teacher=${T}_s4 budget=0.2 || echo "G2kR READS FAILED $T q8uab"
  echo "G2kR READS DONE $T q8uab $(date)"
  [ -f $O/teacher_reads_q8ug_${T}_s4.json ] || $PY $G/geo_g2k.py stage=reads teacher=${T}_s4 draws=q8ug rollouts=gd_q8_ug bench=gd_ug budget=0.2 || echo "G2kR READS FAILED $T q8ug"
  echo "G2kR READS DONE $T q8ug $(date)"
done
