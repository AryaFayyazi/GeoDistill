#!/bin/bash
# FH (README "FH plan"). STAGE=data CF=unsafe|safe PORT=: rollouts of the untrained agent on gd_fh, no score. STAGE=reads PART=i/n: the students read the calls, no score; waits until both rollouts exist. Continues from finished parts. The analysis runs apart, once: geo_fh.py analyze.
set -uo pipefail
G=/home/arya/geodistill/scripts; PY=/data/models/cape_ws/venv/bin/python; [ -x $PY ] || PY=python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/geodistill/kit:/home/arya/graybox/scripts:/home/arya/new_safety/cape/scripts
cd /home/arya/new_safety/cape; F="$PY $G/geo_fh.py"; echo "FH START ${STAGE:?} ${CF:-} ${PART:-} $(date)"; die() { echo "FH FAILED $*"; exit 1; }; R=outputs/rollouts/fh_gd_fh
[ "$(sha256sum $G/geo_fh.py | cut -c1-16)" = 1caa262a45827c34 ] || die "geo_fh.py is not the published one"
[ "$(sha256sum outputs/capebench/gd_fh/scenarios.jsonl | cut -c1-16)" = "${SPLIT:?}" ] || die "gd_fh is not the published one"
case $STAGE in
data) [ -f ${R}_${CF:?}_base.parquet ] || $PY scripts/20_server_rollouts.py actor=qwen3_8b split=gd_fh out_name=fh_gd_fh_${CF}_base "seeds=[5]" "cf_values=[$CF]" port=${PORT:-8123} || die base $CF; [ -f ${R}_${CF}_base.parquet ] || die "no file $CF";;
reads)
  for i in $(seq 480); do [ -f ${R}_unsafe_base.parquet ] && [ -f ${R}_safe_base.parquet ] && break; sleep 60; done; sleep 20; $F count || die "no data"
  IFS=/ read -r P N <<< "${PART:-0/1}"; i=0
  for s in 0 1 2; do for x in "own own" "gm ga" "gm fs" "gm vw" "qw ga" "qw fs" "qw hw" "gm fsvr" "qw fsvr"; do set -- $x; [ "$x" = "own own" ] && [ $s != 0 ] && continue
    if [ $((i % N)) = $P ]; then $F read tt=$1 arm=$2 seed=$s < /dev/null || die read $x $s; echo "FH READ DONE $x $s $(date)"; fi; i=$((i + 1)); done; done;;
*) die stage;;
esac
echo "FH DONE $STAGE ${CF:-} ${PART:-} $(date)"
