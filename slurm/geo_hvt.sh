#!/bin/bash
# HVT (README "HVT lock"): the reads of the Claude Haiku students on the FIN2 data. LOCK=<first 16 hex of results/geo_hvt_config.json>. One GPU of the first machine. No score here. Continues from finished parts.
set -uo pipefail
G=/home/arya/geodistill/scripts; O=/data/models/graybox_ws/outputs/geodistill; D=$O/fin2/hvt_reads_done; C=/home/arya/geodistill/results/geo_hvt_config.json; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/geodistill/kit:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; echo "HVT START $(date)"; die() { echo "HVT FAILED $*"; exit 1; }
[ "$(sha256sum $C | cut -c1-16)" = "${LOCK:?}" ] || die "config is not the locked one"; [ -f $O/fin2/data_done ] || die "no data"; mkdir -p $D
for s in 0 1 2; do for a in hg hv; do [ -f $D/$a.$s ] && continue; $PY $G/geo_hvt.py read arm=$a seed=$s < /dev/null || die read $a $s; touch $D/$a.$s; echo "HVT READ DONE $a $s $(date)"; done; done
echo "HVT DONE $(date)"
