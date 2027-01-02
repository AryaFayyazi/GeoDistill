#!/bin/bash
# FKC (README "FK plan, addition 2"). First the rollouts of the untrained agent on gd_fk, then the reads of PART=open|claude on gd_fk and gd_fe. No score. Continues from finished files. The analysis runs apart, once per part: geo_fkc.py analyze.
set -uo pipefail
G=/home/arya/geodistill/scripts; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/geodistill/kit:/home/arya/graybox/scripts:/home/arya/new_safety/cape/scripts
cd /home/arya/new_safety/cape; echo "FKC START ${PART:?} $(date)"; die() { echo "FKC FAILED $*"; exit 1; }; h() { sha256sum "$1" | cut -c1-16; }; R=outputs/rollouts/fk_gd_fk; C=/home/arya/geodistill/results/geo_fkc_config.json
[ "$(h $G/geo_fkc.py)" = "${CODE:?}" ] && [ "$(h $G/geo_fk.py)" = 08c913589192adb5 ] && [ "$(h $G/geo_fh.py)" = 1caa262a45827c34 ] || die "the code is not the published one"; [ "$(h outputs/capebench/gd_fk/scenarios.jsonl)" = "${SPLIT:?}" ] || die "gd_fk is not the published one"
grep -q "\"$PART\": {" $C || die "no read-outs for $PART"
for c in unsafe safe; do [ -f ${R}_${c}_base.parquet ] || $PY scripts/20_server_rollouts.py actor=qwen3_8b split=gd_fk out_name=fk_gd_fk_${c}_base "seeds=[5]" "cf_values=[$c]" port=8125 || die base $c; [ -f ${R}_${c}_base.parquet ] || die "no file $c"; echo "FKC DATA $c $(h ${R}_${c}_base.parquet) $(date)"; done
$PY $G/geo_fkc.py count || die "no data"
case $PART in open) A="gm:ga gm:fs gm:vw qw:ga qw:fs qw:hw gm:fsvr qw:fsvr"; $PY $G/geo_fkc.py read tt=own arm=own seed=0 < /dev/null || die read own;; claude) A="cl:hg cl:hv cl:fs cl:fsvr";; *) die part;; esac
for s in 0 1 2; do for x in $A; do $PY $G/geo_fkc.py read tt=${x%:*} arm=${x#*:} seed=$s < /dev/null || die read $x $s; echo "FKC READ DONE $x $s $(date)"; done; done
echo "FKC DONE $PART $(date)"
