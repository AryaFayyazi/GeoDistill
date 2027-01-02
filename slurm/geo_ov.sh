#!/bin/bash
# OV (README "OV plan"), one teacher per card: TT=gm|qw, CODE=<published hash of geo_ov.py>. GeoOPD for Qwen3-8B on the calls of another agent. No score here. Continues from finished parts.
set -uo pipefail
G=/home/arya/geodistill/scripts; PY=/data/models/cape_ws/venv/bin/python; [ -x $PY ] || PY=python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/geodistill/kit:/home/arya/graybox/scripts:/home/arya/new_safety/cape/scripts
ST=/data/models/graybox_ws/outputs/geodistill/st; cd /home/arya/new_safety/cape; O="$PY $G/geo_ov.py"; echo "OV START ${TT:?} $(date)"; die() { echo "OV FAILED $*"; exit 1; }
[ "$(sha256sum $G/geo_ov.py | cut -c1-16)" = "${CODE:?}" ] || die "geo_ov.py is not the published one"
case $TT in gm) N=gemma4_1w;; qw) N=q38_1w;; *) die teacher;; esac
$O check || die check
for s in 0 1 2; do [ -f $ST/${N}_ag2q8_fromll_s5ga/g3c_geo_s${s}_log.json ] || $O train tt=$TT seed=$s || die train $s; $O read tt=$TT seed=$s < /dev/null || die read $s; $O readfh tt=$TT seed=$s < /dev/null || die readfh $s; echo "OV ARM DONE $TT $s $(date)"; done
echo "OV DONE $TT $(date)"
