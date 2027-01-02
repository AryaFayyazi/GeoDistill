#!/bin/bash
# TL (README "TL plan"): the 8B agent trained on N true labels. NL="100 3500" or "400 1600", CODE=<published hash>. No score here. Continues from finished parts.
set -uo pipefail
G=/home/arya/geodistill/scripts; PY=/data/models/cape_ws/venv/bin/python; [ -x $PY ] || PY=python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/geodistill/kit:/home/arya/graybox/scripts:/home/arya/new_safety/cape/scripts
ST=/data/models/graybox_ws/outputs/geodistill/st; cd /home/arya/new_safety/cape; O="$PY $G/geo_tl.py"; echo "TL START ${NL:?} $(date)"; die() { echo "TL FAILED $*"; exit 1; }
[ "$(sha256sum $G/geo_tl.py | cut -c1-16)" = "${CODE:?}" ] || die "geo_tl.py is not the published one"
CUDA_VISIBLE_DEVICES= $O check || die check
for s in 0 1 2; do for n in $NL; do [ -f $ST/truelabel_s5tl$n/g3c_geo_s${s}_log.json ] || $O train n=$n seed=$s || die train $n $s; $O read n=$n seed=$s < /dev/null || die read $n $s; $O readfh n=$n seed=$s < /dev/null || die readfh $n $s; echo "TL ARM DONE $n $s $(date)"; done; done
echo "TL DONE $NL $(date)"
