#!/bin/bash
# EXS (README "EXS"): the existing CK students on the seen outside benchmarks. One GPU. Resumable (finished reads are skipped).
set -uo pipefail
G=/home/arya/geodistill/scripts; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; echo "EXS START $(date)"
for s in 0 1 2; do for J in "gm ck" "qw geo" "qw v32" "qw ck" "gm ts" "qw ts"; do set -- $J; for b in ex ax; do $PY $G/geo_exs.py stage=read tt=$1 arm=$2 seed=$s bench=$b || { echo "EXS READ FAILED $J $s $b"; exit 1; }; done; done; echo "EXS SEED DONE $s $(date)"; done
$PY $G/geo_exs.py stage=analyze || { echo "EXS ANALYZE FAILED"; exit 1; }
echo "EXS DONE $(date)"
