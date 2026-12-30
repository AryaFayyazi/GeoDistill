#!/bin/bash
# SA, step 2 (README "SA plan"): the reads of the one test. Only after step 1 is GO. CFG= LOCK=<first 16 hex of its sha256>. One GPU of the first machine. No score here. Continues from finished parts.
set -uo pipefail
G=/home/arya/geodistill/scripts; O=/data/models/graybox_ws/outputs/geodistill; D=$O/fin2/sa_reads_done; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/geodistill/kit:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; echo "SAE START $(date)"; die() { echo "SAE FAILED $*"; exit 1; }
[ "$(sha256sum ${CFG:?} | cut -c1-16)" = "${LOCK:?}" ] || die "config is not the locked one"; [ -f $O/fin2/data_done ] || die "no data"; mkdir -p $D
L=$($PY -c "import json,sys; c=json.load(open(sys.argv[1])); assert c['development GO']; [print(t,a,s) for s in c['seeds'] for t,A in c['teachers'].items() for a in A]" $CFG) || die "no GO"; [ "$(echo "$L" | wc -l)" = 60 ] || die "list length"
[ -f $D/own ] || { TEACHER=gm $PY $G/geo_sa_read.py own < /dev/null || die own; touch $D/own; }
while read -r t a s; do [ -f $D/$t.$a.$s ] && continue
  if [ $a = fsvr ]; then TEACHER=$t $PY $G/geo_sa_read.py readvr seed=$s < /dev/null || die read $t $a $s; else TEACHER=$t $PY $G/geo_sa_read.py read arm=$a seed=$s < /dev/null || die read $t $a $s; fi
  touch $D/$t.$a.$s; echo "SAE READ DONE $t $a $s $(date)"; done <<< "$L"
for g in tsg dog; do $PY $G/geo_sa_guard.py read guard=$g < /dev/null || die guard $g; echo "SAE GUARD DONE $g $(date)"; done
for m in student tsg dog; do [ -f $O/ef/small_$m.json ] || $PY $G/geo_sa_guard.py cost m=$m < /dev/null || die cost $m; done
echo "SAE DONE $(date)"
