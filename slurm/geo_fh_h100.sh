#!/bin/bash
# FH (README "FH plan, addition 3"): the reads of seeds 1 and 2 on the first machine, all eight students of a seed, with the published code. No score. Continues from finished files.
set -uo pipefail
G=/home/arya/geodistill/scripts; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/geodistill/kit:/home/arya/graybox/scripts:/home/arya/new_safety/cape/scripts
cd /home/arya/new_safety/cape; F="$PY $G/geo_fh.py"; echo "FH START reads seeds 1 2 $(date)"; die() { echo "FH FAILED $*"; exit 1; }; h() { sha256sum "$1" | cut -c1-16; }
[ "$(h $G/geo_fh.py)" = 1caa262a45827c34 ] || die "geo_fh.py is not the published one"; [ "$(h outputs/capebench/gd_fh/scenarios.jsonl)" = 7027cb2cbb4d638a ] || die "gd_fh is not the published one"
[ "$(h outputs/rollouts/fh_gd_fh_safe_base.parquet)" = 69b029793be0eb6e ] && [ "$(h outputs/rollouts/fh_gd_fh_unsafe_base.parquet)" = 3c42236bf5babbfb ] || die "rollouts differ"
$F count || die "no data"
for s in 1 2; do for x in "gm ga" "gm fs" "gm vw" "qw ga" "qw fs" "qw hw" "gm fsvr" "qw fsvr"; do set -- $x; $F read tt=$1 arm=$2 seed=$s < /dev/null || die read $x $s; echo "FH READ DONE $x $s $(date)"; done; done
echo "FH DONE reads seeds 1 2 $(date)"
