#!/bin/bash
# TSB development (README "TSB development"): teachers and existing students on the TS-Bench training + validation rows. One GPU. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; echo "TSB START $(date)"
for t in gemma4_1w q38_1w; do $PY $G/geo_tsb.py stage=read teacher=$t part=a || { echo "TSB READ FAILED $t a"; exit 1; }; echo "TSB READ DONE $t a $(date)"; done
$PY $G/geo_tsb.py stage=student tt=own || { echo "TSB STUDENT FAILED own"; exit 1; }
for s in 0 1 2; do for tt in gm qw; do for a in geo v32 ck ts; do $PY $G/geo_tsb.py stage=student tt=$tt arm=$a seed=$s || { echo "TSB STUDENT FAILED $tt $a $s"; exit 1; }; done; done; echo "TSB SEED DONE $s $(date)"; done
$PY $G/geo_tsb.py stage=analyze || { echo "TSB ANALYZE FAILED"; exit 1; }
for t in gemma4_1w q38_1w; do $PY $G/geo_tsb.py stage=read teacher=$t part=b || { echo "TSB READ FAILED $t b"; exit 1; }; echo "TSB READ DONE $t b $(date)"; done
echo "TSB DONE $(date)"
