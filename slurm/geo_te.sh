#!/bin/bash
# TE (README "TE plan"): the teachers and two published guards on the calls of the fact test. Descriptive. One H100.
set -uo pipefail
G=/home/arya/geodistill/scripts; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/geodistill/kit:/home/arya/graybox/scripts:/home/arya/new_safety/cape/scripts
cd /home/arya/new_safety/cape; r=0; h() { sha256sum "$1" | cut -c1-16; }; [ "$(h $G/geo_te.py)" = "${CODE:?}" ] && [ "$(h $G/geo_fh.py)" = 1caa262a45827c34 ] || { echo "TE FAILED code"; exit 1; }
for m in tsg dog gm qw; do $PY $G/geo_te.py read m=$m < /dev/null || { echo "TE FAILED $m"; r=1; }; done
[ $r = 0 ] && { CUDA_VISIBLE_DEVICES= $PY $G/geo_te.py score || { echo "TE FAILED score"; r=1; }; }
echo "TE END $r $(date)"
