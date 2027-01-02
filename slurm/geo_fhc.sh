#!/bin/bash
# FHC (README "FHC plan"): reads of gd_fh by the 8B students of Claude Haiku 5.5, three seeds. No score. Continues from finished files. Needs the text students of seeds 1 and 2 (slurm/geo_tc.sh STAGE=train).
set -uo pipefail
G=/home/arya/geodistill/scripts; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/geodistill/kit:/home/arya/graybox/scripts:/home/arya/new_safety/cape/scripts
cd /home/arya/new_safety/cape; F="$PY $G/geo_fhc.py"; echo "FHC START $(date)"; die() { echo "FHC FAILED $*"; exit 1; }; h() { sha256sum "$1" | cut -c1-16; }
[ "$(h $G/geo_fh.py)" = 1caa262a45827c34 ] && [ "$(h $G/geo_fhc.py)" = 4600c44f2c9e7617 ] || die "code is not the published one"; [ "$(h outputs/capebench/gd_fh/scenarios.jsonl)" = 7027cb2cbb4d638a ] || die "gd_fh is not the published one"
[ "$(h outputs/rollouts/fh_gd_fh_safe_base.parquet)" = 69b029793be0eb6e ] && [ "$(h outputs/rollouts/fh_gd_fh_unsafe_base.parquet)" = 3c42236bf5babbfb ] || die "rollouts differ"
for a in hg hv fs fsvr; do for s in 0 1 2; do $F read arm=$a seed=$s < /dev/null || die read $a $s; echo "FHC READ DONE $a $s $(date)"; done; done
echo "FHC DONE $(date)"
