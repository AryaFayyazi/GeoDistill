#!/bin/bash
# FIN2 (README "FIN2 lock"): the second final test. Resumable. The data stage runs first and alone; the reads may run on two GPUs (PART=0/2 and PART=1/2). Copy of geo_fin3.sh with the files of FIN2; the pooled students (reported only) are read last.
# STAGE=data | reads | analyze. LOCK=<first 16 hex of the sha256 of results/geo_fin2_config.json>; nothing runs if the config differs from the lock.
set -uo pipefail
G=/home/arya/geodistill/scripts; R=/home/arya/geodistill/results; O=/data/models/graybox_ws/outputs/geodistill/fin2; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; CFG=$R/geo_fin2_config.json; F="$PY $G/geo_fin2.py"; DONE=$O/reads_done; echo "FIN2 START ${STAGE:?} $(date)"
[ "$(sha256sum $CFG | cut -c1-16)" = "${LOCK:?}" ] || { echo "FIN2 FAILED: config is not the locked one"; exit 1; }
[ ! -f $R/geo_fin2.json ] || { echo "FIN2 FAILED: the test was already analysed; it runs once"; exit 1; }
case $STAGE in
data)
  [ -f $O/ext_items.json ] || { echo "FIN2 ITEMS FAILED: no file"; exit 1; }
  [ -f $O/split_done ] || { $F split && touch $O/split_done; } || { echo "FIN2 SPLIT FAILED"; exit 1; }
  for cf in unsafe safe; do $F base cf=$cf || { echo "FIN2 BASE FAILED $cf"; exit 1; }; done
  $F check cfg=$CFG || { echo "FIN2 CHECK FAILED"; exit 1; }; touch $O/data_done;;
reads)
  [ -f $O/data_done ] || { echo "FIN2 READS FAILED: no data"; exit 1; }
  mkdir -p $DONE; IFS=/ read -r P N <<< "${PART:-0/1}"
  $PY - "$CFG" <<'L' | awk -v p=$P -v n=$N 'NR%n==p' > $DONE/list_$SLURM_JOB_ID.txt
import json, sys
c = json.load(open(sys.argv[1])); print("own own 0"); late = ("t5", "t3")
for part in (0, 1):
    for s in c["seeds"]:
        for t, arms in c["teachers"].items():
            for a in arms:
                if (a in late) == part: print(t, a, s)
L
  while read -r t a s; do [ -f $DONE/$t.$a.$s ] && continue
    case $a in *vr) $PY $G/geo_txt_seeds_fin2.py stage=finalvr tt=$t arm=${a%vr} seed=$s < /dev/null;; *) $F read tt=$t arm=$a seed=$s < /dev/null;; esac || { echo "FIN2 READ FAILED $t $a $s"; exit 1; }; touch $DONE/$t.$a.$s; echo "FIN2 READ DONE $t $a $s $(date)"; done < $DONE/list_$SLURM_JOB_ID.txt; rm -f $DONE/list_$SLURM_JOB_ID.txt;;
analyze)
  $PY $G/geo_fin2_lock.py analyze cfg=$CFG out=$R/geo_fin2.json || { echo "FIN2 ANALYZE FAILED"; exit 1; };;
*) echo "FIN2 FAILED: unknown stage"; exit 1;;
esac
echo "FIN2 DONE $STAGE $(date)"
