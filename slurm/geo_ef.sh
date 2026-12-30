#!/bin/bash
# EF (README "EF plan"): time, memory, tokens and energy of the three stages on one GPU. A failed stage does not stop the others; it is named at the end. No label and no score is used.
set -uo pipefail
G=/home/arya/geodistill/scripts; O=/data/models/graybox_ws/outputs/geodistill/ef; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/geodistill/kit:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; T="$PY $G/geo_ef.py"; echo "EF START $(date)"; BAD=""
one() { [ -f $O/$1.json ] || { shift; timeout 5400 $T "$@" < /dev/null || BAD="$BAD $*;"; }; echo "EF STAGE END $* $(date)"; }
one run run; one train train; one teach_gm teach tt=gm; one teach_qw teach tt=qw; one teach_go teach tt=go
[ -z "$BAD" ] && echo "EF DONE $(date)" || { echo "EF FAILED $BAD"; exit 1; }
