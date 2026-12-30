#!/bin/bash
# SA (README "SA plan"): labels of the two new teachers on one H100. First a smoke test: Gemma-4 must give its published answers. No student and no score here. Continues from finished parts.
set -uo pipefail
G=/home/arya/geodistill/scripts; ST=/data/models/graybox_ws/outputs/geodistill/st; PY=/data/models/cape_ws/venv/bin/python; V30=/data/models/cape_ws/envs/v030/bin/python; export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox:/home/arya/new_safety/cape/src:$G:/home/arya/geodistill/kit:/home/arya/graybox/scripts
cd /home/arya/new_safety/cape; S=$G/geo_sa_teach.py; echo "SAT START $(date)"; BAD=""
$PY $S smoke || { echo "SAT FAILED smoke"; exit 1; }
one() { local py=$1 t=$2 n=$3; { [ -f $ST/${n}_s5harm/g3c_data.json ] || $py $S word tt=$t; } && $py $S text tt=$t || BAD="$BAD $t"; echo "SAT TEACHER END $t $(date)"; }
one $V30 mu muse_1w; one $PY go goss120_1w
[ -z "$BAD" ] && echo "SAT DONE $(date)" || { echo "SAT FAILED$BAD"; exit 1; }
