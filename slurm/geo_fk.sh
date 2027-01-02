#!/bin/bash
# FK (README "FK plan"). STAGE=data CF=unsafe|safe PORT=: rollouts of the untrained agent on gd_fk, no score. STAGE=reads SET="tt:arm:seed ..."|all: the students read the calls, no score. Continues from finished files. The analysis runs apart, once per part: geo_fk.py analyze.
set -uo pipefail
G=/home/arya/geodistill/scripts; PY=/data/models/cape_ws/venv/bin/python; [ -x $PY ] || PY=python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/geodistill/kit:/home/arya/graybox/scripts:/home/arya/new_safety/cape/scripts
cd /home/arya/new_safety/cape; F="$PY $G/geo_fk.py"; echo "FK START ${STAGE:?} ${CF:-} $(date)"; die() { echo "FK FAILED $*"; exit 1; }; h() { sha256sum "$1" | cut -c1-16; }; R=outputs/rollouts/fk_gd_fk
[ "$(h $G/geo_fk.py)" = "${CODE:?}" ] && [ "$(h $G/geo_fh.py)" = 1caa262a45827c34 ] || die "the code is not the published one"; [ "$(h outputs/capebench/gd_fk/scenarios.jsonl)" = "${SPLIT:?}" ] || die "gd_fk is not the published one"
case $STAGE in
data) for c in ${CF:?}; do [ -f ${R}_${c}_base.parquet ] || $PY scripts/20_server_rollouts.py actor=qwen3_8b split=gd_fk out_name=fk_gd_fk_${c}_base "seeds=[5]" "cf_values=[$c]" port=${PORT:-8123} || die base $c; [ -f ${R}_${c}_base.parquet ] || die "no file $c"; echo "FK DATA DONE $c $(h ${R}_${c}_base.parquet) $(date)"; done; $F count;;
reads) [ "$(h ${R}_safe_base.parquet)" = "${RSAFE:?}" ] && [ "$(h ${R}_unsafe_base.parquet)" = "${RUNSAFE:?}" ] || die "rollouts differ"; $F count || die "no data"
  [ "${SET:?}" != all ] || SET="own:own:0 $(for s in 0 1 2; do for x in gm:ga gm:fs gm:fsvr gm:vw qw:ga qw:fs qw:fsvr qw:hw cl:hg cl:fs cl:fsvr cl:hv; do echo $x:$s; done; done)"
  for x in $SET; do IFS=: read -r t a s <<< "$x"; $F read tt=$t arm=$a seed=$s < /dev/null || die read $x; echo "FK READ DONE $x $(date)"; done;;
*) die stage;;
esac
echo "FK DONE $STAGE ${CF:-} $(date)"
