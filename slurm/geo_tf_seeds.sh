#!/bin/bash
# TF (README "TF plan"), after a GO only: seeds 1 and 2 of the kept design and of fs, with their development reads. Without a GO it ends at once. One GPU. Resumable.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/geodistill/kit:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; T="$PY $G/geo_tf.py"; R=/home/arya/geodistill/results/geo_tf_s0.json; echo "TFS START $(date)"; die() { echo "TFS FAILED $*"; exit 1; }
[ -s $R ] || die "no result of seed 0"
X=$($PY -c "import json; r = json.load(open('$R')); print(r['best design'] if r['GO'] else 'none')") || die result
[ "$X" = none ] && { echo "TFS DONE: no GO, nothing to train $(date)"; exit 0; }
for s in 1 2; do for a in $X fs; do [ -f $ST/claude_haiku55_s5$a/g3c_geo_s${s}_log.json ] || $T train arm=$a seed=$s || die train $a $s; $T read arm=$a seed=$s || die read $a $s; echo "TFS ARM DONE $a $s $(date)"; done
$PY $G/geo_txt_seeds_lowmem.py seed=$s stage=readvr tt=cl arm=fs || die readvr $s; done; echo "TFS DONE $(date)"
