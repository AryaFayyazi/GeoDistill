#!/bin/bash
# WD (README "WD plan"): GeoOPD on more calls, both teachers, seed 0. One GPU. Teacher answers, students, reads, the teacher itself on the development calls, then the published rule once. Continues from finished parts.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/geodistill/kit:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; T="$PY $G/geo_wd.py"; echo "WD START $(date)"; die() { echo "WD FAILED $*"; exit 1; }; name() { [ $1 = gm ] && echo gemma4_1w || echo q38_1w; }
$T selftest || die selftest
for t in gm qw; do echo "WD READ START $t $(date)"; $T tread tt=$t || die tread $t; echo "WD READ END $t $(date)"; done
[ -f $ST/q38_1w_s5gx/g3c_data.json ] || $T data || die data
[ -f $ST/gemma4_1w_s5gx/g3c_geo_s0_log.json ] || $T train tt=gm seed=0 test=1 || die smoke
for t in gm qw; do [ -f $ST/$(name $t)_s5gx/g3c_geo_s0_log.json ] || $T train tt=$t seed=0 || die train $t; $T read tt=$t seed=0 || die read $t; echo "WD ARM DONE $t $(date)"; done
for t in gm qw; do $T tdev tt=$t || die tdev $t; done
[ -f /home/arya/geodistill/results/geo_wd_rule_dev.json ] || $PY $G/geo_wd_score.py rule || die score; echo "WD DONE $(date)"
