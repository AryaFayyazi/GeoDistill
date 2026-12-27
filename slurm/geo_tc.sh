#!/bin/bash
# TC (README "TC plan"). STAGE=train: smoke test, fc with seeds 0, 1, 2, fs with seeds 1, 2, and their reads on the old development rows. STAGE=final CFG= LOCK=: reads of the FIN2 data; no analysis. One GPU. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/geodistill/kit:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; C="$PY $G/geo_tc.py"; T="$PY $G/geo_tf.py"; echo "TC START ${STAGE:?} $(date)"; die() { echo "TC FAILED $*"; exit 1; }
case $STAGE in
train)
  CUDA_VISIBLE_DEVICES= $C selftest || die selftest
  [ -f $ST/claude_haiku55_s5fc/g3c_geo_s0_log.json ] || $C train seed=0 test=1 || die smoke
  for s in 0 1 2; do [ -f $ST/claude_haiku55_s5fc/g3c_geo_s${s}_log.json ] || $C train seed=$s || die train fc $s; $C read seed=$s || die read fc $s; echo "TC ARM DONE fc $s $(date)"; done
  for s in 1 2; do [ -f $ST/claude_haiku55_s5fs/g3c_geo_s${s}_log.json ] || $T train arm=fs seed=$s || die train fs $s; $T read arm=fs seed=$s || die read fs $s; $PY $G/geo_txt_seeds_lowmem.py seed=$s stage=readvr tt=cl arm=fs || die readvr $s; echo "TC ARM DONE fs $s $(date)"; done;;
final)
  [ "$(sha256sum ${CFG:?} | cut -c1-16)" = "${LOCK:?}" ] || die "config is not the locked one"
  O=/data/models/graybox_ws/outputs/geodistill/fin2; [ -f $O/data_done ] || die "no data"; D=$O/tc_reads_done; mkdir -p $D
  for s in 0 1 2; do for a in fc fs gad4 fsvr gad4vr; do [ -f $D/$a.$s ] && continue; $PY $G/geo_tc_lock.py read arm=$a seed=$s < /dev/null || die read $a $s; touch $D/$a.$s; echo "TC READ DONE $a $s $(date)"; done; done;;
*) die "unknown stage";;
esac
echo "TC DONE $STAGE $(date)"
