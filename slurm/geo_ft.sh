#!/bin/bash
# FT (README "FT lock"): the reads of the final test of the fairly trained students. CFG= LOCK=<first 16 hex of its sha256>. No analysis here. One GPU of the first machine. Continues from finished parts.
set -uo pipefail
G=/home/arya/geodistill/scripts; O=/data/models/graybox_ws/outputs/geodistill/fin2; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/geodistill/kit:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; T="$PY $G/geo_ft.py"; echo "FT START $(date)"; die() { echo "FT FAILED $*"; exit 1; }
[ "$(sha256sum ${CFG:?} | cut -c1-16)" = "${LOCK:?}" ] || die "config is not the locked one"; [ -f $O/data_done ] || die "no data"
D=$O/ft_reads_done; mkdir -p $D; $T list cfg=$CFG > $D/list_$SLURM_JOB_ID.txt || die list; [ "$(wc -l < $D/list_$SLURM_JOB_ID.txt)" = 24 ] || die "list length"
for t in gm qw; do [ -f $D/teacher.$t ] && continue; $T tread tt=$t < /dev/null || die tread $t; touch $D/teacher.$t; echo "FT TEACHER DONE $t $(date)"; done
while read -r t a s; do [ -f $D/$t.$a.$s ] && continue; $T read tt=$t arm=$a seed=$s < /dev/null || die read $t $a $s; touch $D/$t.$a.$s; echo "FT READ DONE $t $a $s $(date)"; done < $D/list_$SLURM_JOB_ID.txt
rm -f $D/list_$SLURM_JOB_ID.txt; echo "FT DONE $(date)"
