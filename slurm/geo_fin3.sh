#!/bin/bash
# FIN (README "FIN lock"): the one final test. Resumable; on two GPUs the reads are split (PART=0/2 and PART=1/2), the data stage runs first and alone.
# Copy of geo_fin2.sh 2d82c0c33714e4e6 with one change: the "writes first" reads use geo_txt_seeds_fin.py. Copy of geo_fin.sh; only the analyze stage differs: it runs through geo_fin_lock.py (read-outs of the written arms, Holm over teachers, secondary report).
# STAGE=data | reads | analyze. LOCK=<first 16 hex of the sha256 of results/geo_fin_config.json>; nothing runs if the config differs from the lock.
set -uo pipefail
G=/home/arya/geodistill/scripts; R=/home/arya/geodistill/results; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; CFG=$R/geo_fin_config.json; F="$PY $G/geo_fin.py"; DONE=/data/models/graybox_ws/outputs/geodistill/fin/reads_done; echo "FIN START ${STAGE:?} $(date)"
[ "$(sha256sum $CFG | cut -c1-16)" = "${LOCK:?}" ] || { echo "FIN FAILED: config is not the locked one"; exit 1; }
[ ! -f $R/geo_fin.json ] || { echo "FIN FAILED: the test was already analysed; it runs once"; exit 1; }
case $STAGE in
data)
  [ -f /data/models/graybox_ws/outputs/geodistill/fin/tsb_test_items.json ] || $PY -I $G/geo_fin_items.py build || { echo "FIN ITEMS FAILED"; exit 1; }
  [ -f /data/models/graybox_ws/outputs/geodistill/fin/split_done ] || { $F split && touch /data/models/graybox_ws/outputs/geodistill/fin/split_done; } || { echo "FIN SPLIT FAILED"; exit 1; }      # the split code refuses to overwrite
  for cf in unsafe safe; do $F base cf=$cf || { echo "FIN BASE FAILED $cf"; exit 1; }; done
  $F check || { echo "FIN CHECK FAILED"; exit 1; };;
reads)
  mkdir -p $DONE; IFS=/ read -r P N <<< "${PART:-0/1}"
  $PY - "$CFG" <<'L' | awk -v p=$P -v n=$N 'NR%n==p' > $DONE/list_$SLURM_JOB_ID.txt
import json, sys
c = json.load(open(sys.argv[1])); print("own own 0")      # one seed of every student first, then the next seed; students of one teacher stay together
for s in c["seeds"]:
    for t, arms in c["teachers"].items():
        for a in arms: print(t, a, s)
L
  while read -r t a s; do [ -f $DONE/$t.$a.$s ] && continue
    case $a in *vr) $PY $G/geo_txt_seeds_fin.py stage=finalvr tt=$t arm=${a%vr} seed=$s < /dev/null;; *) $F read tt=$t arm=$a seed=$s < /dev/null;; esac || { echo "FIN READ FAILED $t $a $s"; exit 1; }; touch $DONE/$t.$a.$s; echo "FIN READ DONE $t $a $s $(date)"; done < $DONE/list_$SLURM_JOB_ID.txt; rm -f $DONE/list_$SLURM_JOB_ID.txt;;
analyze)
  $PY $G/geo_fin_lock.py analyze cfg=$CFG out=$R/geo_fin_lock.json || { echo "FIN ANALYZE FAILED"; exit 1; }; $PY $G/geo_fin_lock.py run $G/geo_fin_twins.py cfg=$CFG out=$R/geo_fin_twins.json || { echo "FIN TWINS FAILED"; exit 1; }; $PY $G/geo_fin_lock.py run $G/geo_fin_weights.py cfg=$CFG out=$R/geo_fin_weights.json || { echo "FIN WEIGHTS FAILED"; exit 1; };;
*) echo "FIN FAILED: unknown stage"; exit 1;;
esac
echo "FIN DONE $STAGE $(date)"
