#!/bin/bash
# WE (README "WE plan"): the fair text rival of gx, seed 0, both teachers. Runs only after a GO of the WD rule. One GPU. Continues from finished parts.
set -uo pipefail
G=/home/arya/geodistill/scripts; RS=/home/arya/geodistill/results; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/geodistill/kit:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; T="$PY $G/geo_we.py"; echo "WE START $(date)"; die() { echo "WE FAILED $*"; exit 1; }; name() { [ $1 = gm ] && echo gemma4_1w || echo q38_1w; }
[ -f $RS/geo_wd_rule_dev.json ] || { echo "WE STOP: the WD rule has no result"; exit 0; }
$PY -c "import json,sys; sys.exit(0 if json.load(open('$RS/geo_wd_rule_dev.json')).get('GO') is True else 1)" || { echo "WE STOP: no GO of the WD rule, no text rival is needed"; exit 0; }
[ -f $ST/q38_1w_s5fx/g3c_data.json ] || $T data || die data
$T selftest || die selftest
for t in gm qw; do echo "WE TEXTS START $t $(date)"; $T texts tt=$t || die texts $t; echo "WE TEXTS END $t $(date)"; done
[ -f $ST/gemma4_1w_s5fx/g3c_geo_s0_log.json ] || $T train tt=gm seed=0 test=1 || die smoke
for t in gm qw; do [ -f $ST/$(name $t)_s5fx/g3c_geo_s0_log.json ] || $T train tt=$t seed=0 || die train $t; $T read tt=$t seed=0 || die read $t; $T readvr tt=$t seed=0 || die readvr $t; echo "WE ARM DONE $t $(date)"; done
[ -f $RS/geo_we_rule_dev.json ] || $PY $G/geo_we_score.py rule || die score; echo "WE DONE $(date)"
