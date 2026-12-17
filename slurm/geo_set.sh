#!/bin/bash
# SET (README "SET plan"): three more questions on two suites and on the training pool, then the choice of the set. One GPU. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; echo "SET START $(date)"
for st in fam ext; do for t in gemma4_1w q38_1w; do $PY $G/geo_set.py stage=$st teacher=$t || { echo "SET READ FAILED $st $t"; exit 1; }; echo "SET READ DONE $st $t $(date)"; done; done
$PY $G/geo_set.py stage=analyze || { echo "SET ANALYZE FAILED"; exit 1; }
for t in gemma4_1w q38_1w; do $PY $G/geo_set.py stage=pool teacher=$t || { echo "SET READ FAILED pool $t"; exit 1; }; echo "SET READ DONE pool $t $(date)"; done
echo "SET DONE $(date)"
